import csv
import io
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response

from .robustness_schemas import Experiment, Job, Report

router = APIRouter(prefix="/api/robustness/jobs", tags=["Validation robustness"])


class Lab:
    def __init__(self, placement, forecasting):
        self.placement, self.forecasting = placement, forecasting
        self.jobs = OrderedDict()
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robustness")

    def submit(self, spec):
        if not self.placement or not self.forecasting:
            raise HTTPException(503, "Placement and frozen forecasting are required")
        with self.lock:
            if any(job.state == "running" for job in self.jobs.values()):
                raise HTTPException(409, "Another experiment is running. Please retry after it finishes.")
            if len(self.jobs) >= 4:
                self.jobs.popitem(last=False)
            job = Job(id=uuid4().hex, total=spec.runs)
            self.jobs[job.id] = job
            self.worker.submit(self.run, job, spec)
            return job.model_copy()

    def run(self, job, spec):
        def progress(completed):
            with self.lock:
                job.completed = completed
        try:
            from .robustness import evaluate
            report = evaluate(spec, self.placement, self.forecasting, progress)
            with self.lock:
                job.report = report
                job.state = "completed"
        except Exception:
            logging.getLogger(__name__).exception("Validation experiment failed")
            with self.lock:
                job.state = "failed"

    def get(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "Experiment not found or expired")
            return self.jobs[job_id].model_copy()


@router.post("", status_code=202)
def start(body: Experiment, request: Request) -> Job:
    return request.app.state.lab.submit(body)


@router.get("/{job_id}")
def status(job_id: str, request: Request) -> Job:
    return request.app.state.lab.get(job_id)


def csv_report(report: Report):
    output = io.StringIO(newline="")
    spec = report.experiment.model_dump(exclude={"seeds", "scenarios"})
    writer = None
    for run in report.runs:
        for score in run.scores:
            row = dict(dataset=report.dataset, first_origin=report.first_origin, last_origin=report.last_origin,
                       **spec, algorithm=run.algorithm, scenario=run.scenario, seed=run.seed,
                       sites=len(run.selected_ids), failed_site_steps=run.failed_site_steps,
                       fallback_windows=run.fallback_windows, **score.model_dump())
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    return output.getvalue()


@router.get("/{job_id}/export/{format}", response_class=Response, responses={
    200: {"content": {"text/csv": {}, "application/json": {}}}})
def export(job_id: str, format: Literal["csv", "json"], request: Request) -> Response:
    job = status(job_id, request)
    if not job.report:
        raise HTTPException(409, "Experiment has no completed report")
    return Response(content=csv_report(job.report) if format == "csv" else job.report.model_dump_json(),
                    media_type="text/csv" if format == "csv" else "application/json",
                    headers={"Content-Disposition": f'attachment; filename="validation-{job.id}.{format}"'})
