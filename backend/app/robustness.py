"""Validation-only paired experiments over the integrated METR-LA point network."""
import numpy as np

from src.forecasting.evaluate_early_warning import episodes, first_high
from src.forecasting.metrics import masked_metrics
from src.forecasting.targets import HIGH, remaining_duration, severity_labels, warning_labels

from .placement import PRICE, failures
from .robustness_schemas import Experiment, Report, Run, Scores
from .schemas import PlacementSpec


class FailureNetwork:
    """Member 3's leave-one-out ranking uses the two original corridor metric names."""

    def __init__(self, network):
        self.network = network
        self.sites = network.sites
        self.site_cost = network.site_cost

    def evaluate_selection(self, sites):
        result = self.network.evaluate_selection(sites, budget=len(self.sites) * PRICE)
        return dict(quality_weighted_coverage=result["weighted_coverage"], coverage_ratio=result["coverage"])


def schedule(network, plan, config, scenario):
    sites = plan.selected_ids
    deployed = np.asarray(plan.availability)
    steps = config.windows + 11
    online = np.broadcast_to(deployed, (steps, len(deployed))).copy()
    if not sites or scenario == "intact":
        return online
    # Independent of the random placement stream, paired by deployed column across methods.
    seed = int(np.random.SeedSequence([plan.spec.seed, 5]).generate_state(1)[0])
    args = FailureNetwork(network), sites
    if scenario == "important":
        failure = failures.simulate_most_important_camera_failure(*args, num_steps=steps)
    elif scenario == "dropout":
        failure = failures.simulate_random_dropout(*args, config.dropout_pct / 100, steps, seed)
    elif scenario == "intermittent":
        failure = failures.simulate_intermittent_outages(*args, config.burst_pct / 100,
                                                         config.burst_steps, steps, seed)
    else:
        if scenario.startswith("fixed"):
            count = (len(sites) * int(scenario[5:]) + 50) // 100
        else:
            count = 1 if scenario == "single" else min(len(sites), config.multiple)
        if not count:
            return online
        chosen = np.random.default_rng(seed).permutation(sites)[:count].tolist()
        if count == len(sites):
            failure = failures.simulate_all_cameras_unavailable(*args, num_steps=steps)
        elif count == 1:
            failure = failures.simulate_single_camera_failure(*args, chosen[0], steps)
        else:
            failure = failures.simulate_multiple_camera_failure(*args, chosen, num_steps=steps)
    if list(failure.deployed_sites) != [sid for sid, on in zip(network.site_ids, deployed) if on]:
        raise ValueError("Failure columns differ from canonical deployment")
    online[:, deployed] = failure.availability_mask
    return online


def ratio(a, b):
    return float(a / b) if b else None


def average(values):
    return float(np.mean(values)) if len(values) else None


class ValidationTargets:
    def __init__(self, data, flow, spec):
        self.t = np.asarray(data.starts[spec.start:spec.start + spec.windows]) + 11
        self.future = self.t[:, None] + np.arange(1, 7)
        self.speed = data.mph[self.future]
        self.states = severity_labels(data.mph, data.mask, flow)
        self.origin = self.states[self.t]
        self.labels = self.states[self.future]
        onset, valid, _ = warning_labels(self.origin, self.labels.swapaxes(0, 1))
        self.positive = onset == 1
        self.known = valid | (self.origin == HIGH)
        self.lead, self.uncertain = first_high(self.states, self.t)
        minutes, censored = remaining_duration(self.states, 5)
        self.minutes, self.censored = minutes[self.t], censored[self.t]

    def score(self, online, mph, severity, decision, duration):
        _, events = episodes(self.states, self.t, self.lead, self.uncertain, decision)
        # Attribute each unique episode once, at its last possible evaluated pre-onset origin.
        row = np.minimum(events.start.to_numpy() - 1, self.t[-1]) - self.t[0]
        event_visible = online[row, events.sensor_index.to_numpy()]
        scores = []
        for group, member, subset in (("overall", np.ones_like(online), events),
                                      ("visible", online, events[event_visible]),
                                      ("hidden", ~online, events[~event_visible])):
            valid = member[:, None, :] & (self.labels >= 0)
            paired = valid & np.isfinite(mph) & (severity >= 0)
            errors = masked_metrics(self.speed, mph, paired)
            classes = self.labels[paired].astype(int) * 3 + severity[paired]
            matrix = np.bincount(classes, minlength=9).reshape(3, 3)
            f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
            high = (valid & (self.labels == HIGH)).sum()
            known = member & self.known
            alert = member & (decision == 1)
            positives = (member & self.positive).sum()
            hits = (alert & self.positive).sum()
            false = (alert & known & ~self.positive).sum()
            issued = (known & (decision >= 0)).sum()
            leads = subset.earliest_minutes.dropna().to_numpy()
            complete = member & np.isfinite(self.minutes)
            evaluated = complete & np.isfinite(duration)
            diff = np.abs(duration[evaluated] - self.minutes[evaluated])
            scores.append(Scores(
                group=group, sensor_origins=member.sum(), observed_origins=(member & online & (self.origin >= 0)).sum(),
                speed_targets=valid.sum(), speed_predictions=paired.sum(),
                speed_coverage=ratio(paired.sum(), valid.sum()),
                mae_mph=errors["mae_mph"] if paired.any() else None,
                rmse_mph=errors["rmse_mph"] if paired.any() else None,
                severity_macro_f1=f1.mean() if paired.any() else None,
                high_targets=high, high_recall=ratio(matrix[2, 2], high),
                known_outcomes=known.sum(), positive_events=positives, warning_predictions=issued,
                warning_coverage=ratio(issued, known.sum()), warning_precision=ratio(hits, hits + false),
                warning_recall=ratio(hits, positives), hits=hits, false_alarms=false,
                false_already_high=(alert & (self.origin == HIGH)).sum(),
                unresolved_alerts=(alert & ~known).sum(), false_per_1000=ratio(false * 1000, known.sum()),
                episodes=len(subset), detected=len(leads), episode_recall=ratio(len(leads), len(subset)),
                duplicates=subset.warnings.sum() - len(leads), mean_lead_minutes=average(leads),
                median_lead_minutes=np.median(leads) if len(leads) else None,
                completed=complete.sum(), censored=(member & self.censored).sum(),
                unknown_duration=(member & (self.origin > 0) & ~complete & ~self.censored).sum(),
                duration_predictions=len(diff), duration_coverage=ratio(len(diff), complete.sum()),
                duration_mae_minutes=average(diff)))
        return scores


def infer(service, t, online):
    data = service.replay.data
    mph, severity, decisions, minutes = [], [], [], []
    fallback = 0
    for start in range(0, len(t), 8):
        origins = t[start:start + 8]
        history = origins[:, None] + np.arange(-11, 1)
        enabled = online[history - (t[0] - 11)]
        observed = data.mask[history]
        result = service.predict_batch(data.mph[history], observed, data.times[origins], enabled)
        if (not np.array_equal(result["sensor_ids"], data.sensor_ids)
                or not np.array_equal(result["times"], data.times[origins[:, None] + np.arange(1, 7)])
                or not np.array_equal(result["fallback"], ~(enabled & (observed == 1)).any(axis=(1, 2)))):
            raise ValueError("Misaligned prediction or outage")
        shape = len(origins), len(data.sensor_ids)
        for frame in (result["duration"], result["warning"]):
            if (not np.array_equal(frame.sensor_id, np.tile(data.sensor_ids, len(origins)))
                    or not np.array_equal(frame.origin, np.repeat(data.times[origins], shape[1]))):
                raise ValueError("Misaligned sensor rows")
        fallback += int(result["fallback"].sum())
        mph.append(result["mph"])
        severity.append(result["severity"].labels)
        warning = result["warning"]
        decision = np.where(warning.prediction_valid, warning.warning_status == "early_warning", -1)
        decisions.append(decision.reshape(shape))
        minutes.append(result["duration"].conditional_minutes.to_numpy().reshape(shape))
    return fallback, tuple(np.concatenate(parts) for parts in (mph, severity, decisions, minutes))


def evaluate(spec: Experiment, placement, service, progress=lambda n: None):
    data = service.replay.data
    ids = data.sensor_ids.tolist()
    if placement.network.site_ids != ids or service.stack.flow.sensor_ids.tolist() != ids:
        raise ValueError("Mismatched sensor order")
    truth = ValidationTargets(data, service.stack.flow, spec)
    runs = []
    for seed in spec.seeds:
        for algorithm in ("greedy", "uniform", "random"):
            plan = placement.plan(PlacementSpec(budget=spec.budget, algorithm=algorithm, seed=seed))
            for scenario in ["intact", *spec.scenarios]:
                online = schedule(placement.network, plan, spec, scenario)
                fallback, predictions = infer(service, truth.t, online)
                scores = truth.score(online[11:], *predictions)
                runs.append(Run(algorithm=algorithm, seed=seed, scenario=scenario,
                                selected_ids=plan.selected_ids, fallback_windows=fallback,
                                failed_site_steps=len(plan.selected_ids) * len(online) - online.sum(),
                                online_bits=["".join(row) for row in online.astype("uint8").astype("U1")],
                                scores=scores))
                progress(len(runs))
    def stamp(i):
        return data.times[i].astype("datetime64[s]").item()
    return Report(experiment=spec, sensor_ids=ids, runs=runs, first_history=stamp(truth.t[0] - 11),
                  first_origin=stamp(truth.t[0]), last_origin=stamp(truth.t[-1]),
                  last_speed_target=stamp(truth.t[-1] + 6))
