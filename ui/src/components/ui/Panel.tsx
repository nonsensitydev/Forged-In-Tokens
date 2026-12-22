import type { ReactNode } from "react";

export function Panel({
  header,
  children,
  padded = true,
  className = "",
  bodyClassName = "",
  id,
}: {
  header?: ReactNode;
  children: ReactNode;
  padded?: boolean;
  className?: string;
  bodyClassName?: string;
  id?: string;
}) {
  return (
    <section
      id={id}
      className={`rounded border border-fit-border bg-fit-surface overflow-hidden min-w-0 ${className}`}
    >
      {header}
      <div className={`${padded ? "p-3.5" : ""} ${bodyClassName}`}>{children}</div>
    </section>
  );
}

export function PanelSection({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return <div className={`px-3.5 py-3 border-t border-fit-border first:border-t-0 ${className}`}>{children}</div>;
}
