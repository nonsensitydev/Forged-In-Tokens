import type { ReactNode } from "react";

export function Toolbar({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`rounded border border-fit-border bg-fit-surface px-3 py-2 flex flex-wrap items-center justify-between gap-2 ${className}`}
    >
      {children}
    </div>
  );
}
