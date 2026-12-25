import { useId } from 'react'

export function Interchange() {
  const id = useId()
  return <svg className="interchange" preserveAspectRatio="none" viewBox="0 0 600 340" fill="none" aria-hidden>
    <defs>
      <pattern id={id} width="32" height="32" patternUnits="userSpaceOnUse">
        <path d="M0 4V0H4" stroke="currentColor" opacity=".5" />
      </pattern>
    </defs>
    <rect width="600" height="340" fill={`url(#${id})`} />
    <g stroke="currentColor" strokeWidth=".85">
      {Array.from({ length: 27 }, (_, i) => <path key={i}
        opacity={.25 + i / 38}
        d={`M${125+i*6} 390 C${155+i*4} 215 ${575-i*6} 250 ${575-i*6} 87
        C${575-i*6} ${-76+i*5} ${285+i*4} ${-33+i*3} ${285+i*4} 144
        S${560-i*4} ${260+i*6} 690 ${195+i*6}`} />)}
      {Array.from({ length: 19 }, (_, i) => <path key={i}
        d={`M${42+i*6} 390 C${158+i*3} ${117+i*5} ${360+i*5} ${238+i*4} ${405+i*7} -60`} />)}
      <path d="M64 256H600M192 0V340M448 0V340M224 64H600" strokeDasharray="3 6" opacity=".6" />
      {[ [192,256], [448,64], [448,256] ].map(([x,y]) => <g key={x+y}>
        <circle cx={x} cy={y} r="8" /><circle cx={x} cy={y} r="3" fill="currentColor" />
      </g>)}
    </g>
  </svg>
}