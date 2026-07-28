// Rolling form curve: trailing-window normalized entropy per innings.
// One axis (entropy); strike rate rides in the tooltip, never a second axis.

import type { TimelinePoint } from '../../api/client'
import { axisDefaults, baseOption, useChart } from '../../lib/viz'

export default function Timeline({ points, title }: { points: TimelinePoint[]; title: string }) {
  const ref = useChart(
    (t) => ({
      ...baseOption(t),
      grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
      title: { text: title, left: 0, textStyle: { color: t.textPrimary, fontSize: 13 } },
      tooltip: {
        ...baseOption(t).tooltip,
        trigger: 'axis',
        axisPointer: { type: 'line', lineStyle: { color: t.baseline } },
        formatter: (ps: any) => {
          const p = points[ps[0].dataIndex]
          return `<b>${p.date}</b><br/>Unpredictability: ${p.value_norm.toFixed(2)} out of 1<br/>Strike rate in this stretch: ${p.strike_rate}<br/>Based on the last ${p.n} balls`
        },
      },
      xAxis: {
        type: 'category',
        data: points.map((p) => p.date),
        ...axisDefaults(t),
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        min: (v: { min: number }) => Math.max(0, Math.floor(v.min * 20) / 20),
        max: (v: { max: number }) => Math.min(1, Math.ceil(v.max * 20) / 20),
        ...axisDefaults(t),
      },
      series: [
        {
          type: 'line',
          showSymbol: false,
          lineStyle: { width: 2, color: t.series1 },
          itemStyle: { color: t.series1 },
          emphasis: { scale: 1.5 },
          data: points.map((p) => +p.value_norm.toFixed(4)),
        },
      ],
    }),
    [points.length, points[points.length - 1]?.match_id, title],
  )
  return <div ref={ref} style={{ height: 260 }} />
}
