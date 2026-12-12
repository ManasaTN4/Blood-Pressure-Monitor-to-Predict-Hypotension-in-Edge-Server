import React, { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { PYTHON_SCRIPTS } from '../lib/pythonTemplates';

export const PythonCodePanel: React.FC = () => {
  const [activeFile, setActiveFile] = useState<string>(PYTHON_SCRIPTS[0].filename);
  const [copied, setCopied] = useState(false);

  const current =
    PYTHON_SCRIPTS.find((s) => s.filename === activeFile) ?? PYTHON_SCRIPTS[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(current.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored if clipboard blocked
    }
  };

  const handleDownload = () => {
    const blob = new Blob([current.code], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = current.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      id="python-scripts"
      className="bg-white border border-slate-200 rounded-lg p-6 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            04. Local CLI Reference Scripts
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Run the exact Case Study II workflow locally with Python and scikit-learn.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
          {PYTHON_SCRIPTS.map((script) => {
            const isActive = script.filename === activeFile;
            return (
              <button
                key={script.filename}
                type="button"
                onClick={() => setActiveFile(script.filename)}
                className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {script.filename}
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-50 border border-slate-200 rounded-lg px-4 py-3">
        <div className="space-y-0.5">
          <div className="text-xs font-medium text-slate-700">
            {current.stepLabel} · <code className="font-mono text-blue-700">{current.command}</code>
          </div>
          <p className="text-xs text-slate-500">{current.summary}</p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Download {current.filename}
          </button>
        </div>
      </div>

      <div className="bg-slate-900 rounded-lg p-4 overflow-x-auto max-h-[420px]">
        <pre className="text-xs font-mono leading-relaxed text-slate-100">
          <code>{current.code}</code>
        </pre>
      </div>
    </section>
  );
};
