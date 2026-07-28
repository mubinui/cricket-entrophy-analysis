// Predictability-vs-effectiveness scatter. Single series (one entity class),
// so one hue and no legend; median lines split the quadrants.

import { useNavigate } from 'react-router-dom'
import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'
import type { PlayerSearchRow } from '../../api/client'
import { axisDefaults, baseOption, readTokens } from '../../lib/viz'

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  return s.length ? s[Math.floor(s.length / 2)] : 0
}

export default function Quadrant({
  rows,
  role,
}: {
  rows: PlayerSearchRow[]
  role: 'batter' | 'bowler'
}) {
  const navigate = useNavigate()
  const ref = useRef<HTMLDivElement>(null)

  const x = (r: PlayerSearchRow) =>
    role === 'batter' ? (r.entropy_norm ?? 0) : (r.conceded_entropy_norm ?? 0)
  const y = (r: PlayerSearchRow) => (role === 'batter' ? (r.strike_rate ?? 0) : (r.economy ?? 0))

  useEffect(() => {
    if (!ref.current || !rows.length) return
    const chart = echarts.init(ref.current)
    const render = () => {
      const t = readTokens()
      chart.setOption(
        {
          ...baseOption(t),
          grid: { left: 8, right: 16, top: 34, bottom: 34, containLabel: true },
          tooltip: {
            ...baseOption(t).tooltip,
            formatter: (p: any) => {
              const r = rows[p.dataIndex]
              return `<b>${r.name}</b><br/>${role === 'batter' ? 'Strike rate (runs per 100 balls)' : 'Economy (runs per over)'}: ${y(r)}<br/>Unpredictability: ${x(r).toFixed(2)} out of 1<br/>Career balls here: ${r.balls}`
            },
          },
          xAxis: {
            type: 'value',
            name:
              role === 'batter'
                ? 'unpredictability score — further right = harder to bowl at'
                : 'variety of results conceded — further right = less control',
            nameLocation: 'middle',
            nameGap: 26,
            nameTextStyle: { color: t.textMuted },
            min: (v: { min: number }) => Math.floor(v.min * 50) / 50,
            max: (v: { max: number }) => Math.ceil(v.max * 50) / 50,
            ...axisDefaults(t),
          },
          yAxis: {
            type: 'value',
            name: role === 'batter' ? 'strike rate — runs per 100 balls' : 'economy — runs per over',
            // align left so the axis title grows into the plot instead of
            // clipping at the container's left edge
            nameTextStyle: { color: t.textMuted, align: 'left' },
            min: (v: { min: number }) => Math.floor(v.min / 10) * 10,
            ...axisDefaults(t),
          },
          series: [
            {
              type: 'scatter',
              symbolSize: 9,
              itemStyle: { color: t.series1, opacity: 0.75 },
              emphasis: {
                itemStyle: { opacity: 1, borderColor: t.surface, borderWidth: 2 },
                label: {
                  show: true,
                  formatter: (p: any) => rows[p.dataIndex].name,
                  color: t.textPrimary,
                  position: 'top',
                },
              },
              markLine: {
                silent: true,
                symbol: 'none',
                label: { show: false },
                lineStyle: { color: t.baseline, type: 'dashed' },
                data: [{ xAxis: median(rows.map(x)) }, { yAxis: median(rows.map(y)) }],
              },
              data: rows.map((r) => [+x(r).toFixed(4), y(r)]),
            },
          ],
        },
        true,
      )
    }
    render()
    chart.on('click', (p) => {
      void navigate(`/${role}/${rows[p.dataIndex as number].player_id}`)
    })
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
  }, [rows, role])

  return <div ref={ref} style={{ height: 420 }} />
}
