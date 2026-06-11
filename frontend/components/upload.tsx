"use client";

import { useRef, useState } from "react";
import { Upload } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { toast } from "sonner";
import { uploadFiles, fetchIngestionStatus } from "@/lib/api";
import {
  UploadResponse,
  UploadStatus,
  IngestionStatusResponse,
} from "@/types/upload";
import { Loader2 } from "lucide-react";

const statusText: { [key in UploadStatus]: string } = {
  [UploadStatus.Skipped]: "File type not supported, skipping.",
  [UploadStatus.Uploading]: "Uploading files...",
  [UploadStatus.Processing]: "Generating embeddings...",
  [UploadStatus.Success]: "Files successfully ingested and ready to use.",
  [UploadStatus.Failed]: "Failed to process files.",
};

export default function UploadDialogContent() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [status, setStatus] = useState<UploadStatus | null>(null);

  const handleClick = () => {
    inputRef.current?.click();
  };

  const poll = async (fileName: string, retries = 12): Promise<void> => {
    if (retries <= 0) {
      throw new Error("Polling timeout");
    }

    const cleanFileName = fileName.replace(/\.[^/.]+$/, "");

    const response: IngestionStatusResponse =
      await fetchIngestionStatus(cleanFileName);

    if (!response.indexed) {
      await new Promise((resolve) => setTimeout(resolve, 10000));
      return poll(fileName, retries - 1);
    }
  };

  const startPolling = async () => {
    try {
      setStatus(UploadStatus.Processing);

      await Promise.all(files.map((file) => poll(file.name)));

      setStatus(UploadStatus.Success);
    } catch (error) {
      console.error("Polling failed:", error);
      setStatus(UploadStatus.Failed);
    }
  };

  const handleUpload = async () => {
    if (files.length === 0) {
      toast("No files selected for upload.");
      return;
    }
    try {
      setStatus(UploadStatus.Uploading);
      const data: UploadResponse[] = (await uploadFiles(files)).results;
      for (const fileResponse of data) {
        if (fileResponse.status === UploadStatus.Processing) {
          setStatus(UploadStatus.Processing);
          break;
        }
      }
      await startPolling();
    } catch (error) {
      console.error("Upload failed:", error);
      toast.error("Failed to upload files.");
      setStatus(UploadStatus.Failed);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files) return;

    setFiles(Array.from(e.target.files));
    console.log(
      "Selected files:",
      Array.from(e.target.files).map((f) => f.name),
    );
  };

  return (
    <div className="space-y-4">
      <div
        onClick={handleClick}
        className="border rounded-lg p-8 cursor-pointer flex flex-col items-center gap-2"
      >
        <Upload className="h-8 w-8" />
        <p>Click to upload files</p>
      </div>

      <Input
        ref={inputRef}
        type="file"
        multiple
        className="hidden"
        onChange={handleChange}
      />

      {files.length > 0 && (
        <div className="space-y-2">
          {files.map((file) => (
            <div key={file.name}>{file.name}</div>
          ))}
        </div>
      )}

      {status && (
        <div className="border rounded-lg p-4 flex items-center gap-3">
          {status === UploadStatus.Processing && (
            <Loader2 className="h-5 w-5 animate-spin" />
          )}

          {status === UploadStatus.Success && (
            <div className="text-green-600 text-xl">✓</div>
          )}

          {status === UploadStatus.Failed && (
            <div className="text-red-600 text-xl">✕</div>
          )}

          <div>
            <p className="font-medium">
              {status === UploadStatus.Processing && "Processing"}
              {status === UploadStatus.Success && "Completed"}
              {status === UploadStatus.Failed && "Failed"}
            </p>

            <p className="text-sm text-muted-foreground">
              {statusText[status]}
            </p>
          </div>
        </div>
      )}

      <Button
        onClick={handleUpload}
        disabled={status === UploadStatus.Processing || files.length === 0}
      >
        {status === UploadStatus.Processing ? (
          <>
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            Processing...
          </>
        ) : (
          "Upload"
        )}
      </Button>
    </div>
  );
}
