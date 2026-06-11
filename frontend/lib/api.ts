const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchSessionId() {
  const response = await fetch(`${API_URL}/session/new`);
  const data = await response.json();
  return data.session_id;
}

export async function uploadFiles(files: File[]) {
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  const response = await fetch(`${API_URL}/ingest`, {
    method: "POST",
    body: formData,
  });
  return response.json();
}

export async function fetchIngestionStatus(fileName: string) {
  const response = await fetch(`${API_URL}/document/${fileName}/status`);
  return response.json();
}
