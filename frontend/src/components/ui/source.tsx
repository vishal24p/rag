import { type ReactNode } from "react";
import { FileText } from "lucide-react";
import { Popover } from "radix-ui";

// Adapted from prompt-kit Source (MIT) for retrieved passage previews.
export function Source({ children }: { children: ReactNode }) {
  return <Popover.Root>{children}</Popover.Root>;
}

export function SourceTrigger({ label, title }: { label: number; title: string }) {
  return (
    <Popover.Trigger asChild>
      <button type="button" className="citation" aria-label={`Source ${label}: ${title}`}>
        {label}
      </button>
    </Popover.Trigger>
  );
}

export function SourceContent({ title, description }: { title: string; description: string }) {
  return (
    <Popover.Portal>
      <Popover.Content
        aria-label={title}
        side="top"
        align="start"
        sideOffset={8}
        collisionPadding={12}
        className="citation-overlay"
      >
        <div className="citation-header">
          <FileText className="size-3.5" aria-hidden="true" />
          <span>{title}</span>
        </div>
        <pre className="citation-passage" tabIndex={0} aria-label="Retrieved passage">
          {description}
        </pre>
      </Popover.Content>
    </Popover.Portal>
  );
}
