// Shared ECharts plumbing: read palette roles from CSS custom properties so
// charts follow the light/dark theme, re-rendering on scheme change.

import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'

export interface VizTokens {
  surface: string
  textPrimary: string
  textSecondary: string
  textMuted: string
  grid: string
  baseline: string
  series1: string
  series2: string
  series3: string
  series6: string
  ordinal: string[]
}

export function readTokens(): VizTokens {
  const s = getComputedStyle(document.documentElement)
  const v = (name: string) => s.getPropertyValue(name).trim()
  return {
    surface: v('--surface-1'),
    textPrimary: v('--text-primary'),
    textSecondary: v('--text-secondary'),
    textMuted: v('--text-muted'),
    grid: v('--grid'),
    baseline: v('--baseline'),
    series1: v('--series-1'),
    series2: v('--series-2'),
    series3: v('--series-3'),
    series6: v('--series-6'),
    ordinal: [1, 2, 3, 4, 5, 6].map((i) => v(`--ord-${i}`)),
  }
}

/** Outcome classes -> colors: ordinal blue ramp for runs, red for wicket. */
export function outcomeColors(t: VizTokens): Record<string, string> {
  return {
    dot: t.ordinal[0],
    '1': t.ordinal[1],
    '2': t.ordinal[2],
    '3': t.ordinal[3],
    '4': t.ordinal[4],
    '6': t.ordinal[5],
    W: t.series6,
  }
}

export function baseOption(t: VizTokens): echarts.EChartsOption {
  return {
    backgroundColor: 'transparent',
    textStyle: { color: t.textSecondary, fontFamily: '"Inter Variable", Inter, system-ui, -apple-system, sans-serif' },
    tooltip: {
      backgroundColor: t.surface,
      borderColor: t.grid,
      textStyle: { color: t.textPrimary },
    },
    grid: { left: 8, right: 16, top: 28, bottom: 8, containLabel: true },
  }
}

export function axisDefaults(t: VizTokens) {
  return {
    axisLine: { lineStyle: { color: t.baseline } },
    axisTick: { show: false },
    axisLabel: { color: t.textMuted },
    splitLine: { lineStyle: { color: t.grid } },
  }
}

/** Mount an ECharts instance; re-render on data + color-scheme change. */
export function useChart(build: (t: VizTokens) => echarts.EChartsOption, deps: unknown[]) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!ref.current) return
    const chart = echarts.init(ref.current)
    const render = () => chart.setOption(build(readTokens()), true)
    render()

    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    mq.addEventListener('change', render)
    const ro = new ResizeObserver(() => chart.resize())
    ro.observe(ref.current)
    return () => {
      mq.removeEventListener('change', render)
      ro.disconnect()
      chart.dispose()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return ref
}
