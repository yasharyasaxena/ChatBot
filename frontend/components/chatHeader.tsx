import { PanelLeft, Plus } from "lucide-react";
import Link from "next/link";
import { Button } from "./ui/button";
import { fetchSessionId } from "@/lib/api";

export default function ChatHeader() {
  return (
    <div className="sticky top-0 rounded-full mx-auto flex w-full max-w-5xl items-center gap-4 border-b border-border/60 bg-card/70 px-4 py-3 backdrop-blur sm:px-6 lg:px-8">
      <Link href="/" className="flex items-center gap-3">
        <div className="flex items-center gap-3">
          <div className="flex size-10 items-center justify-center rounded-full bg-primary text-primary-foreground shadow-sm shadow-primary/20">
            <PanelLeft className="size-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight">DocChat</p>
            <p className="text-xs text-muted-foreground">
              Knowledge, instantly unlocked
            </p>
          </div>
        </div>
      </Link>
      <div className="ml-auto">
        <Button
          variant="outline"
          size="sm"
          className="rounded-full"
          onClick={() => {
            fetchSessionId().then((sessionId) => {
              localStorage.setItem("sessionId", sessionId);
              window.location.href = `/chat/${sessionId}`;
            });
          }}
        >
          <Plus className="size-4" />
          New Chat
        </Button>
      </div>
    </div>
  );
}
