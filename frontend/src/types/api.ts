export interface ApiErrorBody {
  detail?: string | { loc: (string | number)[], msg: string, type: string }[]
}
