// Horizontal bars of normalized entropy per context, with bootstrap-CI
// whiskers. Cells under the reliability threshold render greyed with N shown.

import type { MetricCell } from '../../api/client'
import { axisDefaults, baseOption, useChart } from '../../lib/viz'
import { contextLabel } from '../../lib/labels'

const LOG2K = Math.log2(7)

export default function EntropyCells({
  cells,
  title,
}: {
  cells: Record<string, MetricCell>
  title: string
}) {
  const entries = Object.entries(cells).sort((a, b) => b[1].n - a[1].n)
  const ref = useChart(
    (t) => ({
      ...baseOption(t),
      title: { text: title, left: 0, textStyle: { color: t.textPrimary, fontSize: 13 } },
      tooltip: {
        ...baseOption(t).tooltip,
        formatter: (p: any) => {
          const [name, c] = entries[p.dataIndex]
          return `<b>${contextLabel(name)}</b><br/>Unpredictability: ${c.value_norm.toFixed(2)} out of 1<br/>Likely true range: ${(c.ci_lo / LOG2K).toFixed(2)} – ${(c.ci_hi / LOG2K).toFixed(2)}<br/>Based on ${c.n} balls${c.reliable ? '' : ' — too few to be confident'}`
        },
      },
      grid: { left: 8, right: 16, top: 28, bottom: 32, containLabel: true },
      xAxis: {
        type: 'value',
        min: 0,
        max: 1,
        name: 'unpredictability score — 0 = predictable, 1 = anything can happen',
        nameLocation: 'middle',
        nameGap: 26,
        nameTextStyle: { color: t.textMuted },
        ...axisDefaults(t),
      },
      yAxis: {
        type: 'category',
        data: entries.map(([k]) => k),
        ...axisDefaults(t),
        axisLabel: {
          color: t.textSecondary,
          formatter: (name: string) => {
            const c = cells[name]
            return `{a|${contextLabel(name)}}\n{b|${c?.n ?? 0} balls}`
          },
          rich: {
            a: { color: t.textSecondary, lineHeight: 16 },
            b: { color: t.textMuted, fontSize: 10, lineHeight: 12 },
          },
        },
        splitLine: { show: false },
      },
      series: [
        {
          type: 'bar',
          barWidth: 14,
          itemStyle: {
            borderRadius: [0, 4, 4, 0],
            color: (p: any) => (entries[p.dataIndex][1].reliable ? t.series1 : t.grid),
          },
          data: entries.map(([, c]) => +c.value_norm.toFixed(4)),
        },
        {
          type: 'custom',
          silent: true,
          renderItem: (_p: any, api: any) => {
            const i = api.value(0) as number
            const c = entries[i][1]
            const y = api.coord([0, i])[1]
            const [xLo] = api.coord([c.ci_lo / LOG2K, i])
            const [xHi] = api.coord([c.ci_hi / LOG2K, i])
            const stroke = c.reliable ? t.textSecondary : t.textMuted
            return {
              type: 'group',
              children: [
                { type: 'line', shape: { x1: xLo, y1: y, x2: xHi, y2: y }, style: { stroke, lineWidth: 1.5 } },
                { type: 'line', shape: { x1: xLo, y1: y - 4, x2: xLo, y2: y + 4 }, style: { stroke, lineWidth: 1.5 } },
                { type: 'line', shape: { x1: xHi, y1: y - 4, x2: xHi, y2: y + 4 }, style: { stroke, lineWidth: 1.5 } },
              ],
            }
          },
          data: entries.map((_, i) => [i]),
        },
      ],
    }),
    [JSON.stringify(cells), title],
  )
  return <div ref={ref} style={{ height: Math.max(160, 60 + entries.length * 44) }} />
}
