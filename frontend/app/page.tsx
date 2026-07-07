"use client";
import { ArrowRight, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogTitle,
  DialogDescription,
  DialogTrigger,
  DialogContent,
  DialogHeader,
} from "@/components/ui/dialog";
import { onClickGetStarted } from "@/lib/utils";
import Header from "@/components/header";

export default function Home() {
  return (
    <main className="relative min-h-screen overflow-hidden bg-background text-foreground">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,rgba(56,189,248,0.18),transparent_34%),radial-gradient(circle_at_bottom_right,rgba(148,163,184,0.12),transparent_28%),linear-gradient(180deg,rgba(255,255,255,0.03),transparent_32%)]" />
      <div className="absolute inset-x-0 top-0 h-px bg-linear-to-r from-transparent via-border to-transparent" />

      <div className="relative mx-auto flex min-h-screen w-full max-w-7xl flex-col px-4 py-6 sm:px-6 lg:px-8">
        <Header />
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
              <Button
                className="h-11 rounded-full px-6"
                onClick={onClickGetStarted}
              >
                Start Chatting
                <ArrowRight className="size-4" />
              </Button>
              <Dialog>
                <DialogTrigger asChild>
                  <Button
                    variant="secondary"
                    className="h-11 rounded-full px-6"
                  >
                    <Sparkles className="size-4" />
                    Demo Video
                  </Button>
                </DialogTrigger>
                <DialogContent className="sm:max-w-2xl">
                  <DialogHeader>
                    <DialogTitle>Demo Video</DialogTitle>
                    <DialogDescription>
                      Watch our demo video to see DocChat in action.
                    </DialogDescription>
                  </DialogHeader>
                  <div className="aspect-video w-full">
                    <iframe
                      src="https://www.youtube.com/watch?v=qDh70UJAf-I"
                      className="h-full w-full"
                      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                      allowFullScreen
                    />
                  </div>
                </DialogContent>
              </Dialog>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
