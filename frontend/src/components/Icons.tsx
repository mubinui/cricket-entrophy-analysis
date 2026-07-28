// Flat 2D stroke icon set — one style everywhere (24px grid, 1.8 stroke,
// currentColor) so icons inherit text color and read as one family.

import type { SVGProps } from 'react'

function Base({ children, ...props }: SVGProps<SVGSVGElement>) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="1em"
      height="1em"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      {...props}
    >
      {children}
    </svg>
  )
}

export const IconHome = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M4 10.5 12 4l8 6.5V19a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 19Z" />
    <path d="M9.5 20.5v-6h5v6" />
  </Base>
)

export const IconUsers = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <circle cx="9" cy="8" r="3.2" />
    <path d="M3.5 19.5c.6-3.1 2.8-4.7 5.5-4.7s4.9 1.6 5.5 4.7" />
    <path d="M15.5 5.4a3.2 3.2 0 0 1 0 5.2M18 15.1c1.4.7 2.3 2 2.6 3.9" />
  </Base>
)

export const IconVersus = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M4 7h11m0 0-3-3m3 3-3 3" />
    <path d="M20 17H9m0 0 3-3m-3 3 3 3" />
  </Base>
)

export const IconVideo = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <rect x="3" y="6" width="13" height="12" rx="2.5" />
    <path d="m16 10.5 4.2-2.4a.5.5 0 0 1 .8.4v7a.5.5 0 0 1-.8.4L16 13.5" />
  </Base>
)

export const IconSearch = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <circle cx="11" cy="11" r="6.5" />
    <path d="m20 20-3.8-3.8" />
  </Base>
)

export const IconPlay = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M8 5.8v12.4a.6.6 0 0 0 .9.5l9.6-6.2a.6.6 0 0 0 0-1L8.9 5.3a.6.6 0 0 0-.9.5Z" />
  </Base>
)

export const IconEye = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M2.5 12S6 5.8 12 5.8 21.5 12 21.5 12 18 18.2 12 18.2 2.5 12 2.5 12Z" />
    <circle cx="12" cy="12" r="2.8" />
  </Base>
)

export const IconCheck = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="m5 12.5 4.5 4.5L19 7.5" />
  </Base>
)

export const IconCheckCircle = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="9" />
    <path d="m8.2 12.3 2.6 2.6 5-5.3" />
  </Base>
)

export const IconAlert = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M12 4.5 2.8 19.5h18.4L12 4.5Z" />
    <path d="M12 10v4.2M12 16.8v.2" />
  </Base>
)

export const IconUpload = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M12 16V5m0 0L7.5 9.5M12 5l4.5 4.5" />
    <path d="M4 16.5V18a2.5 2.5 0 0 0 2.5 2.5h11A2.5 2.5 0 0 0 20 18v-1.5" />
  </Base>
)

export const IconChart = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M4 4v15a1 1 0 0 0 1 1h15" />
    <path d="m7.5 14.5 4-4.5 3 3 5-6" />
  </Base>
)

export const IconArrowUp = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M12 19V5m0 0-5.5 5.5M12 5l5.5 5.5" />
  </Base>
)

export const IconArrowDown = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="M12 5v14m0 0-5.5-5.5M12 19l5.5-5.5" />
  </Base>
)

export const IconBat = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <path d="m14.5 3.5 6 6-8.5 8.5a2.5 2.5 0 0 1-3.5 0l-2.5-2.5a2.5 2.5 0 0 1 0-3.5Z" />
    <path d="m5 16-1.5 4.5L8 19" />
  </Base>
)

export const IconBall = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p}>
    <circle cx="12" cy="12" r="8.5" />
    <path d="M6.5 18.5c2-4.5 7-9.5 11.8-11.8" strokeDasharray="1 2.6" />
  </Base>
)

export const IconSpinner = (p: SVGProps<SVGSVGElement>) => (
  <Base {...p} className={`spin ${p.className ?? ''}`}>
    <path d="M12 3a9 9 0 1 0 9 9" />
  </Base>
)
