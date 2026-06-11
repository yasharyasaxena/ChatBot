export interface UploadResponse {
  fileName: string;
  status: string;
  reason?: string;
}

export enum UploadStatus {
  Skipped = "skipped",
  Uploading = "uploading",
  Processing = "processing",
  Success = "success",
  Failed = "failed",
}

export interface IngestionStatusResponse {
  document: string;
  indexed: boolean;
}
