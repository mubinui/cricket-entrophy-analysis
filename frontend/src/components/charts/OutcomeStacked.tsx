// 100% stacked horizontal bars: what each ball turned into, per context.
// Runs use the ordinal blue ramp (magnitude), "Out" the categorical red;
// 2px surface gaps between segments. Legend uses plain-language labels.

import type { MetricCell } from '../../api/client'
import { axisDefaults, baseOption, outcomeColors, useChart } from '../../lib/viz'
import { OUTCOME_LABELS, OUTCOME_LABELS_SHORT, contextLabel } from '../../lib/labels'

const CLASSES = ['dot', '1', '2', '3', '4', '6', 'W']

export default function OutcomeStacked({
  cells,
  title,
}: {
  cells: Record<string, MetricCell>
  title: string
}) {
  const entries = Object.entries(cells).sort((a, b) => b[1].n - a[1].n)
  const ref = useChart(
    (t) => {
      const colors = outcomeColors(t)
      return {
        ...baseOption(t),
        grid: { left: 8, right: 16, top: 56, bottom: 32, containLabel: true },
        title: { text: title, top: 0, left: 0, textStyle: { color: t.textPrimary, fontSize: 13 } },
        legend: {
          top: 26,
          left: 0,
          data: CLASSES.map((c) => OUTCOME_LABELS_SHORT[c]),
          textStyle: { color: t.textSecondary, fontSize: 11 },
          itemWidth: 12,
          itemHeight: 12,
          itemGap: 10,
        },
        tooltip: {
          ...baseOption(t).tooltip,
          formatter: (p: any) => {
            const c = entries[p.dataIndex][1]
            const cls = CLASSES[p.seriesIndex]
            const n = c.counts[cls] ?? 0
            return `<b>${contextLabel(entries[p.dataIndex][0])}</b><br/>${OUTCOME_LABELS[cls]}: ${n} of ${c.n} balls (${((100 * n) / c.n).toFixed(1)}%)`
          },
        },
        xAxis: {
          type: 'value',
          max: 1,
          name: 'share of balls faced',
          nameLocation: 'middle',
          nameGap: 26,
          nameTextStyle: { color: t.textMuted },
          ...axisDefaults(t),
          axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%`, color: t.textMuted },
        },
        yAxis: {
          type: 'category',
          data: entries.map(([k]) => contextLabel(k)),
          ...axisDefaults(t),
          axisLabel: { color: t.textSecondary },
          splitLine: { show: false },
        },
        series: CLASSES.map((cls) => ({
          name: OUTCOME_LABELS_SHORT[cls],
          type: 'bar' as const,
          stack: 'mix',
          barWidth: 18,
          itemStyle: { color: colors[cls], borderColor: t.surface, borderWidth: 1 },
          emphasis: { focus: 'series' as const },
          data: entries.map(([, c]) => +((c.counts[cls] ?? 0) / Math.max(c.n, 1)).toFixed(4)),
        })),
      }
    },
    [JSON.stringify(cells), title],
  )
  return <div ref={ref} style={{ height: Math.max(210, 110 + entries.length * 40) }} />
}
