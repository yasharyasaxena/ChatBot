"use client";

import {
  FormEvent,
  KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { SendHorizontal, Sparkles } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

type ChatMessage = {
  id: string;
  role: "ai" | "human";
  content: string;
};

type ChatSessionPageProps = {
  params: {
    sessionId: string;
  };
};

const starterCopy = [
  "Ask about a brochure, compare properties, or request a summary.",
  "Your conversation stays in this room with messages aligned by speaker.",
];

function createId() {
  return (
    globalThis.crypto?.randomUUID?.() ??
    `${Date.now()}-${Math.random().toString(16).slice(2)}`
  );
}

export default function ChatSessionPage({ params }: ChatSessionPageProps) {
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isSending, setIsSending] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLDivElement>(null);

  const hasMessages = messages.length > 0;

  const composerPosition = useMemo(
    () =>
      hasMessages
        ? {
            bottom: "1.5rem",
            transform: "translateX(-50%)",
          }
        : {
            bottom: "30%",
            transform: "translate(-50%, 50%)",
          },
    [hasMessages],
  );

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages]);

  useEffect(() => {
    if (!hasMessages) {
      composerRef.current
        ?.querySelector<HTMLTextAreaElement>("textarea")
        ?.focus();
    }
  }, [hasMessages]);

  const submitMessage = () => {
    const trimmed = draft.trim();

    if (!trimmed || isSending) {
      return;
    }

    const userMessage: ChatMessage = {
      id: createId(),
      role: "human",
      content: trimmed,
    };

    setIsSending(true);
    setMessages((current) => [...current, userMessage]);
    setDraft("");

    window.setTimeout(() => {
      setMessages((current) => [
        ...current,
        {
          id: createId(),
          role: "ai",
          content:
            "I can help with that. Share the document details you want to compare and I will break them down clearly.",
        },
      ]);
      setIsSending(false);
    }, 450);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    submitMessage();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitMessage();
    }
  };

  return (
    <main className="relative min-h-screen overflow-hidden bg-background text-foreground">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,rgba(56,189,248,0.14),transparent_34%),radial-gradient(circle_at_bottom_right,rgba(148,163,184,0.12),transparent_28%),linear-gradient(180deg,rgba(255,255,255,0.03),transparent_32%)]" />
      <div className="absolute inset-x-0 top-0 h-px bg-linear-to-r from-transparent via-border to-transparent" />

      <div
        ref={scrollRef}
        className="relative h-screen overflow-y-auto px-4 pb-44 pt-6 sm:px-6 lg:px-8"
      >
        <div className="mx-auto flex min-h-full w-full max-w-5xl flex-col">
          <div
            className={cn(
              "flex-1",
              hasMessages ? "pb-10" : "flex items-center justify-center",
            )}
          >
            {hasMessages ? (
              <div className="w-full space-y-4 pt-4 sm:pt-6">
                <div className="mx-auto flex w-full max-w-3xl items-center justify-between border-b border-border/60 pb-4 text-sm text-muted-foreground">
                  <span>DocChat room</span>
                  <span>{params.sessionId}</span>
                </div>

                <div className="mx-auto w-full max-w-3xl space-y-4">
                  {messages.map((message) => {
                    const isHuman = message.role === "human";

                    return (
                      <div
                        key={message.id}
                        className={cn(
                          "flex items-end gap-3",
                          isHuman ? "justify-end" : "justify-start",
                        )}
                      >
                        {!isHuman ? (
                          <div className="flex size-9 shrink-0 items-center justify-center rounded-full border border-border/60 bg-card text-xs font-semibold text-muted-foreground">
                            AI
                          </div>
                        ) : null}

                        <div
                          className={cn(
                            "max-w-[min(100%,42rem)] rounded-3xl border px-4 py-3 text-sm leading-6 shadow-sm sm:px-5 sm:py-4",
                            isHuman
                              ? "rounded-br-md border-primary/20 bg-primary text-primary-foreground"
                              : "rounded-bl-md border-border/70 bg-card text-foreground",
                          )}
                        >
                          {message.content}
                        </div>

                        {isHuman ? (
                          <div className="flex size-9 shrink-0 items-center justify-center rounded-full border border-border/60 bg-muted text-xs font-semibold text-foreground">
                            You
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="mx-auto flex w-full max-w-3xl flex-col items-center gap-6 text-center">
                <div className="space-y-3">
                  <p className="text-xs font-semibold uppercase tracking-[0.3em] text-muted-foreground">
                    DocChat
                  </p>
                  <h1 className="text-4xl font-semibold tracking-tight text-balance sm:text-5xl">
                    Start a conversation.
                  </h1>
                  <p className="mx-auto max-w-xl text-base leading-7 text-muted-foreground sm:text-lg">
                    {starterCopy[0]} {starterCopy[1]}
                  </p>
                </div>
                <Sparkles className="size-12 text-primary" />
              </div>
            )}
          </div>
        </div>
      </div>

      <div
        ref={composerRef}
        className="fixed left-1/2 z-20 w-[min(100vw-1.5rem,56rem)] transition-[bottom,transform] duration-500 ease-out sm:w-[min(100vw-3rem,56rem)]"
        style={composerPosition}
      >
        <form onSubmit={handleSubmit}>
          <div className="flex items-end gap-3 rounded-[1.5rem] border border-border/60 bg-background px-4 py-3 shadow-sm">
            <Textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Type your message..."
              className="min-h-12 flex-1 resize-none border-0 bg-transparent px-0 py-1 text-base shadow-none placeholder:text-muted-foreground focus-visible:ring-0"
              rows={1}
            />

            <Button
              type="submit"
              size="icon"
              className="size-11 rounded-full"
              disabled={!draft.trim() || isSending}
            >
              <SendHorizontal className="size-4" />
              <span className="sr-only">Send message</span>
            </Button>
          </div>
        </form>
      </div>
    </main>
  );
}
