/** A file picker that also takes a drop: one picture (or clip) in. */
import { jsx } from "../jsx.js";

export function Pick(props: { accept: string; label: string; onFile: (f: File) => void }) {
  const take = (list: FileList | null | undefined): void => {
    const f = list?.[0];
    if (f) props.onFile(f);
  };
  return (
    <div class="drop pick"
         on={{
           dragover: (e: DragEvent) => e.preventDefault(),
           drop: (e: DragEvent) => { e.preventDefault(); take(e.dataTransfer?.files); },
         }}>
      <label class="tbtn filebtn">
        {props.label}
        <input type="file" class="hide" attrs={{ accept: props.accept }}
               on={{ change: (e: Event) => { const t = e.target as HTMLInputElement; take(t.files); t.value = ""; } }} />
      </label>
      <span class="hint">or drop one here</span>
    </div>
  );
}
