export type ChatMessage = {
  id: string;
  role: "ai" | "human";
  content: string;
};

export type WSMessage =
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

export enum Status {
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

export const StatusMessages = {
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

export const statusColorMap = {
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
