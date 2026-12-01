import { useEffect, useRef, type ReactNode } from "react";

interface Props {
  title: string;
  children: ReactNode;
  onClose: () => void;
  compact?: boolean;
}

export function Drawer({ title, children, onClose, compact = false }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    dialog.showModal();
    return () => { if (dialog.open) dialog.close(); };
  }, []);

  return (
    <dialog
      className={`drawer${compact ? " drawer-compact" : ""}`} ref={ref} aria-label={title}
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClick={event => {
        if (event.target !== event.currentTarget) return;
        const bounds = event.currentTarget.getBoundingClientRect();
        if (event.clientX < bounds.left || event.clientX > bounds.right) onClose();
      }}
    >
      <div className="drawer-header">
        <div>
          <p className="drawer-title">{title}</p>
          <div className="app-context">
            <span className="data-chip">Synthetic demo data</span>
            <span className="advisory">Advisory only. A human decides.</span>
          </div>
        </div>
        <button className="button secondary" type="button" onClick={onClose}>Close</button>
      </div>
      <div className="drawer-content">{children}</div>
    </dialog>
  );
}
