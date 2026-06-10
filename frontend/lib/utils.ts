import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { fetchSessionId } from "./api";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const onClickGetStarted = async () => {
  try {
    if (localStorage.getItem("sessionId")) {
      window.location.href = `/chat/${localStorage.getItem("sessionId")}`;
      return;
    }
    const sessionId = await fetchSessionId();
    localStorage.setItem("sessionId", sessionId);
    window.location.href = `/chat/${sessionId}`;
  } catch (error) {
    console.error("Failed to create session:", error);
  }
};

export function createId() {
  return (
    globalThis.crypto?.randomUUID?.() ??
    `${Date.now()}-${Math.random().toString(16).slice(2)}`
  );
}
