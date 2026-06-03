import { ArrowRight, PanelLeft, Sparkles } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export default function Home() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-background text-foreground">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,rgba(56,189,248,0.18),transparent_34%),radial-gradient(circle_at_bottom_right,rgba(148,163,184,0.12),transparent_28%),linear-gradient(180deg,rgba(255,255,255,0.03),transparent_32%)]" />
      <div className="absolute inset-x-0 top-0 h-px bg-linear-to-r from-transparent via-border to-transparent" />

      <div className="relative mx-auto flex min-h-screen w-full max-w-7xl flex-col px-4 py-6 sm:px-6 lg:px-8">
        <header className="flex items-center justify-between rounded-full border border-border/60 bg-card/70 px-4 py-3 backdrop-blur md:px-5">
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

          <div className="hidden items-center gap-2 md:flex">
            <Badge
              variant="secondary"
              className="rounded-full px-3 py-1 text-xs font-medium"
            >
              RAG workspace
            </Badge>
            <Badge
              variant="outline"
              className="rounded-full px-3 py-1 text-xs font-medium"
            >
              Source-aware
            </Badge>
          </div>

          <Button variant="outline" size="sm" className="rounded-full">
            Get Started
          </Button>
        </header>

        <section className="flex flex-1 items-center py-8 lg:py-10">
          <div className="space-y-8">
            <div className="space-y-4">
              <Badge className="w-fit rounded-full px-3 py-1 text-xs font-medium uppercase tracking-[0.25em]">
                DocChat assistant
              </Badge>
              <div className="space-y-4">
                <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-balance sm:text-5xl lg:text-7xl">
                  Ask your documents and get answers you can trust.
                </h1>
                <p className="max-w-2xl text-base leading-7 text-muted-foreground sm:text-lg">
                  DocChat searches your uploaded brochures, surfaces the right
                  passages, and packages the result into a clean, source-backed
                  response.
                </p>
              </div>
            </div>

            <div className="flex flex-col gap-3 sm:flex-row">
              <Button className="h-11 rounded-full px-6">
                Start Chatting
                <ArrowRight className="size-4" />
              </Button>
              <Button variant="secondary" className="h-11 rounded-full px-6">
                <Sparkles className="size-4" />
                Get Started
              </Button>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
