"use client";
import { PanelLeft } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { onClickGetStarted } from "@/lib/utils";
import Link from "next/link";

export default function Header({
  ...props
}: React.HTMLAttributes<HTMLElement>) {
  return (
    <header
      className={`flex items-center justify-between rounded-full border border-border/60 bg-card/70 px-4 py-3 backdrop-blur md:px-5 ${props.className}`}
    >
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

      <Button
        variant="outline"
        size="sm"
        className="rounded-full"
        onClick={onClickGetStarted}
      >
        Get Started
      </Button>
    </header>
  );
}
