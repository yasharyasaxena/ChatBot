"use client";

import {
  FormEvent,
  KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useParams } from "next/navigation";
import { RefreshCw, SendHorizontal, Sparkles } from "lucide-react";

import MarkdownRenderer from "@/components/markdown";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import ChatHeader from "@/components/chatHeader";
import { toast } from "sonner";

type ChatMessage = {
  id: string;
  role: "ai" | "human";
  content: string;
};

type WSMessage =
  | {
      type: "status";
      node: Status;
    }
  | {
      type: "clarification_needed";
      message: string;
    }
  | {
      type: "token";
      node: string;
      content: string;
    }
  | {
      type: "end";
      final: string;
    }
  | {
      type: "error";
      message: string;
    };

enum Status {
  SummarizeHistory = "summarize_history",
  RewriteQuery = "rewrite_query",
  Orchestrator = "orchestrator",
  SearchChildChunks = "search_child_chunks",
  RetrieveParentChunks = "retrieve_parent_chunks",
  CompressContext = "compress_context",
  FallbackResponse = "fallback_response",
  CollectAnswer = "collect_answer",
  AggregateAnswers = "aggregate_answers",
}

const StatusMessages = {
  [Status.SummarizeHistory]: "Analyzing conversation history...",
  [Status.RewriteQuery]: "Understanding your question...",
  [Status.Orchestrator]: "Evaluating data requirements...",
  [Status.SearchChildChunks]: "Searching knowledge base...",
  [Status.RetrieveParentChunks]: "Reading document context...",
  [Status.CompressContext]: "Synthesizing retrieved information...",
  [Status.FallbackResponse]: "Drafting alternative response...",
  [Status.CollectAnswer]: "Drafting answer...",
  [Status.AggregateAnswers]: "Finalizing response...",
} as const;

const statusColorMap = {
  [Status.SummarizeHistory]: "text-blue-500",
  [Status.RewriteQuery]: "text-green-500",
  [Status.Orchestrator]: "text-yellow-500",
  [Status.SearchChildChunks]: "text-purple-500",
  [Status.RetrieveParentChunks]: "text-pink-500",
  [Status.CompressContext]: "text-cyan-500",
  [Status.FallbackResponse]: "text-orange-500",
  [Status.CollectAnswer]: "text-teal-500",
  [Status.AggregateAnswers]: "text-red-500",
} as const;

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

export default function ChatSessionPage() {
  const [draft, setDraft] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isSending, setIsSending] = useState(false);
  const [status, setStatus] = useState<Status | null>(null);
  const [failedMessageId, setFailedMessageId] = useState<string | null>(null);
  const [isReconnecting, setIsReconnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const { sessionId } = useParams();
  const socketRef = useRef<WebSocket | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLDivElement>(null);
  const messagesRef = useRef<ChatMessage[]>([]);
  const failedMessageIdRef = useRef<string | null>(null);
  const isReconnectingRef = useRef(false);
  const isSendingRef = useRef(false);

  useEffect(() => {
    isSendingRef.current = isSending;
  }, [isSending]);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  useEffect(() => {
    failedMessageIdRef.current = failedMessageId;
  }, [failedMessageId]);

  useEffect(() => {
    isReconnectingRef.current = isReconnecting;
  }, [isReconnecting]);

  const handleConnectionFailure = (errorMessage = "Connection lost") => {
    if (!isSendingRef.current) return;

    setIsSending(false);

    setMessages((prev) => {
      const copy = [...prev];

      const last = copy[copy.length - 1];

      if (last?.role === "ai" && last.content === "") {
        copy.pop();
      }

      return copy;
    });

    const lastHuman = [...messagesRef.current]
      .reverse()
      .find((m) => m.role === "human");

    setFailedMessageId(lastHuman?.id ?? null);

    setError(errorMessage);

    toast.error(`${errorMessage}. Please reconnect.`);
  };

  useEffect(() => {
    const checkHistory = () => {
      const history = JSON.parse(localStorage.getItem("chatHistory") || "{}");
      setMessages(history[sessionId as string] || []);
    };
    checkHistory();
  }, [sessionId]);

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

  const connectSocket = () => {
    const socket = new WebSocket(
      `${process.env.NEXT_PUBLIC_WS_URL}/ws/${sessionId}`,
    );

    socket.onopen = () => {
      if (isReconnectingRef.current && failedMessageIdRef.current) {
        const failedMessage = messagesRef.current.find(
          (m) => m.id === failedMessageIdRef.current,
        );

        if (failedMessage) {
          setDraft(failedMessage.content);

          setMessages((prev) =>
            prev.filter((m) => m.id !== failedMessageIdRef.current),
          );
        }

        setFailedMessageId(null);
        setError(null);
        setIsReconnecting(false);

        composerRef.current
          ?.querySelector<HTMLTextAreaElement>("textarea")
          ?.focus();
      }
      console.log("Connected");
    };

    socket.onmessage = (event) => {
      const data: WSMessage = JSON.parse(event.data);

      console.log("Received message:", data);

      switch (data.type) {
        case "status":
          setStatus(data.node);
          break;

        case "token":
          if (data.node !== "aggregate_answers") break;
          setMessages((prev) => {
            const copy = [...prev];

            const last = copy[copy.length - 1];

            if (last?.role === "ai") {
              copy[copy.length - 1] = {
                ...last,
                content: last.content + data.content,
              };
            }

            return copy;
          });

          break;

        case "clarification_needed":
          setIsSending(false);
          setStatus(null);
          setMessages((prev) => {
            const copy = [...prev];

            const last = copy[copy.length - 1];

            if (last?.role === "ai") {
              copy[copy.length - 1] = {
                ...last,
                content: last.content + data.message,
              };
            }

            return copy;
          });
          break;

        case "end":
          setStatus(null);
          setIsSending(false);
          break;

        case "error":
          setError(data.message);
          handleConnectionFailure(data.message);
          break;
      }
    };

    socket.onerror = () => {
      handleConnectionFailure();
    };

    socket.onclose = () => {
      if (isReconnectingRef.current) return;

      handleConnectionFailure();
    };

    socketRef.current = socket;
  };

  useEffect(() => {
    connectSocket();

    return () => {
      socketRef.current?.close();
    };
  }, [sessionId]);

  useEffect(() => {
    function saveHistory(messages: ChatMessage[]) {
      const history = JSON.parse(localStorage.getItem("chatHistory") || "{}");
      history[sessionId as string] = messages;
      localStorage.setItem("chatHistory", JSON.stringify(history));
    }
    saveHistory(messages);
  }, [sessionId, messages]);

  const submitMessage = () => {
    const trimmed = draft.trim();

    if (!trimmed || isSending) {
      return;
    }

    if (!socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
      console.error("Socket not connected");
      return;
    }

    const userMessage: ChatMessage = {
      id: createId(),
      role: "human",
      content: trimmed,
    };

    const aiPlaceholder: ChatMessage = {
      id: createId(),
      role: "ai",
      content: "",
    };

    setMessages((prev) => [...prev, userMessage, aiPlaceholder]);

    setDraft("");
    setIsSending(true);

    socketRef.current.send(
      JSON.stringify({
        message: trimmed,
      }),
    );
  };

  const retryMessage = () => {
    if (isReconnecting) return;

    socketRef.current?.close();

    setIsReconnecting(true);

    connectSocket();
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
          <ChatHeader />
          <div
            className={cn(
              "flex-1",
              hasMessages ? "pb-10" : "flex items-center justify-center",
            )}
          >
            {hasMessages ? (
              <div className="w-full space-y-4 pt-4 sm:pt-6">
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
                        <div className="flex max-w-[min(100%,42rem)] flex-col gap-1">
                          {!isHuman &&
                          isSending &&
                          status &&
                          message.id === messages[messages.length - 1]?.id ? (
                            <div
                              className={cn(
                                "max-w-3xl text-sm",
                                statusColorMap[status],
                              )}
                            >
                              {StatusMessages[status]}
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
                            {isHuman ? (
                              message.content
                            ) : (
                              <MarkdownRenderer content={message.content} />
                            )}
                          </div>
                        </div>

                        {isHuman && message.id === failedMessageId ? (
                          <Button
                            variant="outline"
                            size="icon"
                            disabled={isReconnecting}
                            onClick={retryMessage}
                          >
                            <RefreshCw
                              className={cn(
                                "size-4",
                                isReconnecting && "animate-spin",
                              )}
                            />
                          </Button>
                        ) : null}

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
