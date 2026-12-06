import React from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md";
}

export function Button({
  variant = "secondary",
  size = "md",
  className,
  children,
  ...rest
}: ButtonProps) {
  const variants = {
    primary:
      "bg-sky-500 text-slate-950 hover:bg-sky-400 border-transparent font-medium",
    secondary:
      "bg-[#1a1f28] text-slate-100 hover:bg-[#232a36] border-[#2b3240]",
    ghost:
      "bg-transparent text-slate-300 hover:bg-[#1a1f28] hover:text-white border-transparent",
    danger:
      "bg-red-500/15 text-red-300 hover:bg-red-500/25 border-red-500/30",
  };
  const sizes = {
    sm: "h-7 px-2.5 text-xs gap-1.5",
    md: "h-8 px-3 text-xs gap-1.5",
  };
  return (
    <button
      {...rest}
      className={cn(
        "inline-flex items-center justify-center rounded-md border transition-colors disabled:opacity-40 disabled:pointer-events-none cursor-pointer",
        variants[variant],
        sizes[size],
        className,
      )}
    >
      {children}
    </button>
  );
}

export function Badge({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide border border-[#2a3140] bg-[#181c24] text-slate-300",
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Input({
  className,
  ...rest
}: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      {...rest}
      className={cn(
        "h-8 w-full rounded-md border border-[#2a3140] bg-[#0e1116] px-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none",
        className,
      )}
    />
  );
}
