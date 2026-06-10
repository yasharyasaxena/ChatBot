const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchSessionId() {
  const response = await fetch(`${API_URL}/session/new`);
  const data = await response.json();
  return data.session_id;
}
