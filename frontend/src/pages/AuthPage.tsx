import React, { useState } from 'react';
import { BookOpen, Lock, Moon, ShieldCheck, Sun } from 'lucide-react';
import { api, ApiError } from '../api/client';
import type { User } from '../types';

interface AuthPageProps {
  onAuthenticated: (user: User) => void;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
}

export function AuthPage({ onAuthenticated, theme, onToggleTheme }: AuthPageProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const user =
        mode === 'login'
          ? await api.login(email.trim(), password)
          : await api.register(email.trim(), password);
      onAuthenticated(user);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to reach the server.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen text-ink flex flex-col">
      <header className="h-14 px-6 flex items-center justify-between border-b border-line bg-surface/90">
        <div className="flex items-center gap-2.5">
          <BookOpen className="w-4 h-4 text-accent" aria-hidden="true" />
          <span className="font-serif font-semibold tracking-tight text-lg">Vellum</span>
          <span className="hidden sm:inline text-line-strong">|</span>
          <span className="hidden sm:inline editorial-kicker">Archival Research Edition</span>
        </div>
        <button
          type="button"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
          className="h-8 w-8 inline-flex items-center justify-center rounded border border-line bg-surface hover:border-line-strong transition-colors"
        >
          {theme === 'light' ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
        </button>
      </header>

      <main className="flex-1 flex items-center justify-center p-4 sm:p-6">
        <div className="w-full max-w-md paper-sheet rounded p-7 sm:p-8">
          <div className="text-center pb-5 mb-5 border-b border-line">
            <p className="editorial-kicker mb-2">Personal Reading Room</p>
            <h1 className="font-serif text-2xl sm:text-[26px] font-semibold tracking-tight text-ink leading-snug">
              {mode === 'login' ? 'Enter your study desk' : 'Open a new folio'}
            </h1>
            <p className="font-serif text-sm text-muted mt-2 leading-relaxed">
              Cited reading, retrieval benchmarks, and faithful answers drawn solely from your uploaded PDFs.
            </p>
          </div>

          <div
            className="flex border-b border-line mb-5"
            role="tablist"
            aria-label="Authentication mode"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              onClick={() => {
                setMode('login');
                setError(null);
              }}
              className={`flex-1 pb-2.5 text-xs uppercase tracking-[0.12em] font-semibold border-b-2 transition-colors ${
                mode === 'login'
                  ? 'border-accent text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              onClick={() => {
                setMode('register');
                setError(null);
              }}
              className={`flex-1 pb-2.5 text-xs uppercase tracking-[0.12em] font-semibold border-b-2 transition-colors ${
                mode === 'register'
                  ? 'border-accent text-ink'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              Create account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label htmlFor="auth-email" className="block editorial-kicker mb-1.5">
                Email address
              </label>
              <input
                id="auth-email"
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="scholar@university.edu"
                className="w-full px-3 py-2 text-sm rounded border border-line bg-canvas/50 text-ink placeholder:text-muted/60"
              />
            </div>

            <div>
              <label htmlFor="auth-password" className="block editorial-kicker mb-1.5">
                Password
              </label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={8}
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 8 characters"
                className="w-full px-3 py-2 text-sm rounded border border-line bg-canvas/50 text-ink placeholder:text-muted/60"
              />
            </div>

            {error && (
              <div
                role="alert"
                className="text-xs px-3 py-2 rounded border border-red-300 dark:border-red-900 bg-red-50/80 dark:bg-red-950/40 text-red-900 dark:text-red-200"
              >
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full py-2.5 px-4 rounded bg-accent hover:bg-accent-hover text-white text-xs uppercase tracking-[0.12em] font-semibold transition-colors disabled:opacity-60"
            >
              {loading ? 'Please wait…' : mode === 'login' ? 'Sign in' : 'Create account'}
            </button>
          </form>

          <div className="mt-5 pt-4 border-t border-line space-y-1.5 text-[11px] text-muted">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-3.5 h-3.5 text-accent shrink-0" aria-hidden="true" />
              <span>Private per-account library, vectors, and reading history.</span>
            </div>
            <div className="flex items-center gap-2">
              <Lock className="w-3.5 h-3.5 text-accent shrink-0" aria-hidden="true" />
              <span>Argon2id password hashes &amp; hashed HttpOnly session cookies.</span>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
