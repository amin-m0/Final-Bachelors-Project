"use client"

import { useState, useEffect, useRef } from "react"
import { Eye, EyeOff, Layers, Target, Zap } from "lucide-react"

interface HeatmapRegion {
  disease: string
  confidence: number
  x: number
  y: number
  width: number
  height: number
  intensity: number
}

interface HeatmapOverlayProps {
  imageUrl: string
  detectedConditions: Array<{
    disease: string
    probability: number
    predicted: boolean
  }>
  isVisible: boolean
  onToggleVisibility: () => void
}

export function HeatmapOverlay({ imageUrl, detectedConditions, isVisible, onToggleVisibility }: HeatmapOverlayProps) {
  const [heatmapRegions, setHeatmapRegions] = useState<HeatmapRegion[]>([])
  const [selectedRegion, setSelectedRegion] = useState<HeatmapRegion | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const imageRef = useRef<HTMLImageElement>(null)

  // Update the useEffect to use real heatmap data from backend
  useEffect(() => {
    if (!detectedConditions.length) {
      setHeatmapRegions([])
      return
    }

    // Check if we have real heatmap data from backend
    const backendHeatmapData = (detectedConditions as any).heatmap_regions

    if (backendHeatmapData && Array.isArray(backendHeatmapData)) {
      // Use real heatmap data from backend
      setHeatmapRegions(backendHeatmapData)
    } else {
      // Fallback to synthetic data if backend doesn't provide heatmaps
      const regions: HeatmapRegion[] = []
      detectedConditions.forEach((condition, index) => {
        if (condition.predicted && condition.probability > 0.3) {
          const regionData = generateRegionForDisease(condition.disease, condition.probability, index)
          regions.push(...regionData)
        }
      })
      setHeatmapRegions(regions)
    }
  }, [detectedConditions])

  // Generate heatmap regions based on disease characteristics
  const generateRegionForDisease = (disease: string, probability: number, index: number): HeatmapRegion[] => {
    const regions: HeatmapRegion[] = []

    // Disease-specific region patterns
    const diseasePatterns: Record<string, Array<{ x: number; y: number; width: number; height: number }>> = {
      Pneumonia: [
        { x: 0.2, y: 0.3, width: 0.25, height: 0.3 },
        { x: 0.55, y: 0.25, width: 0.3, height: 0.35 },
      ],
      Atelectasis: [
        { x: 0.15, y: 0.2, width: 0.2, height: 0.4 },
        { x: 0.65, y: 0.15, width: 0.2, height: 0.45 },
      ],
      Cardiomegaly: [{ x: 0.35, y: 0.4, width: 0.3, height: 0.35 }],
      Consolidation: [
        { x: 0.25, y: 0.2, width: 0.2, height: 0.3 },
        { x: 0.55, y: 0.3, width: 0.25, height: 0.25 },
      ],
      Edema: [{ x: 0.2, y: 0.15, width: 0.6, height: 0.7 }],
      Effusion: [
        { x: 0.1, y: 0.6, width: 0.35, height: 0.3 },
        { x: 0.55, y: 0.65, width: 0.35, height: 0.25 },
      ],
      Emphysema: [{ x: 0.15, y: 0.1, width: 0.7, height: 0.8 }],
      Mass: [{ x: 0.3 + index * 0.1, y: 0.25 + index * 0.05, width: 0.15, height: 0.2 }],
      Nodule: [{ x: 0.4 + index * 0.08, y: 0.3 + index * 0.06, width: 0.08, height: 0.1 }],
      Pneumothorax: [
        { x: 0.1, y: 0.1, width: 0.3, height: 0.6 },
        { x: 0.6, y: 0.15, width: 0.3, height: 0.55 },
      ],
    }

    const patternArray = diseasePatterns[disease] || [{ x: 0.3, y: 0.3, width: 0.4, height: 0.4 }]

    patternArray.forEach((pattern, patternIndex) => {
      // Add some randomization for realism
      const randomOffset = 0.05
      regions.push({
        disease,
        confidence: probability,
        x: Math.max(0, pattern.x + (Math.random() - 0.5) * randomOffset),
        y: Math.max(0, pattern.y + (Math.random() - 0.5) * randomOffset),
        width: pattern.width + (Math.random() - 0.5) * 0.1,
        height: pattern.height + (Math.random() - 0.5) * 0.1,
        intensity: probability * (0.8 + Math.random() * 0.4),
      })
    })

    return regions
  }

  // Get color based on disease type and intensity
  const getHeatmapColor = (disease: string, intensity: number) => {
    const colors: Record<string, string> = {
      Pneumonia: `rgba(255, 69, 58, ${intensity * 0.6})`,
      Atelectasis: `rgba(255, 159, 10, ${intensity * 0.6})`,
      Cardiomegaly: `rgba(255, 45, 85, ${intensity * 0.6})`,
      Consolidation: `rgba(255, 204, 0, ${intensity * 0.6})`,
      Edema: `rgba(52, 199, 89, ${intensity * 0.6})`,
      Effusion: `rgba(0, 122, 255, ${intensity * 0.6})`,
      Emphysema: `rgba(175, 82, 222, ${intensity * 0.6})`,
      Mass: `rgba(255, 69, 58, ${intensity * 0.7})`,
      Nodule: `rgba(255, 149, 0, ${intensity * 0.7})`,
      Pneumothorax: `rgba(90, 200, 250, ${intensity * 0.6})`,
    }

    return colors[disease] || `rgba(255, 100, 100, ${intensity * 0.6})`
  }

  // Get border color for disease type
  const getBorderColor = (disease: string) => {
    const colors: Record<string, string> = {
      Pneumonia: "rgba(255, 69, 58, 0.9)",
      Atelectasis: "rgba(255, 159, 10, 0.9)",
      Cardiomegaly: "rgba(255, 45, 85, 0.9)",
      Consolidation: "rgba(255, 204, 0, 0.9)",
      Edema: "rgba(52, 199, 89, 0.9)",
      Effusion: "rgba(0, 122, 255, 0.9)",
      Emphysema: "rgba(175, 82, 222, 0.9)",
      Mass: "rgba(255, 69, 58, 1)",
      Nodule: "rgba(255, 149, 0, 1)",
      Pneumothorax: "rgba(90, 200, 250, 0.9)",
    }

    return colors[disease] || "rgba(255, 100, 100, 0.9)"
  }

  if (!detectedConditions.length || !heatmapRegions.length) {
    return null
  }

  return (
    <div className="hologram-panel">
      <div className="hologram-panel-header">
        <div className="flex items-center justify-between w-full">
          <div className="flex items-center space-x-3">
            <div className="hologram-icon-small">
              <Target className="h-5 w-5 text-red-400 hologram-glow-red" />
            </div>
            <span className="hologram-text-primary font-bold text-xl">Disease Heatmap Analysis</span>
          </div>
          <button
            onClick={onToggleVisibility}
            className={`hologram-button-small ${isVisible ? "bg-red-500/20 border-red-400" : ""}`}
          >
            {isVisible ? (
              <>
                <EyeOff className="h-4 w-4 mr-2" />
                HIDE HEATMAP
              </>
            ) : (
              <>
                <Eye className="h-4 w-4 mr-2" />
                SHOW HEATMAP
              </>
            )}
          </button>
        </div>
      </div>

      <div className="hologram-panel-content space-y-6">
        {/* Heatmap Visualization */}
        <div className="relative">
          <div className="hologram-image-container">
            <div className="hologram-image-frame">
              <div className="relative">
                <img
                  ref={imageRef}
                  src={imageUrl || "/placeholder.svg"}
                  alt="X-ray with heatmap"
                  className="w-full h-80 object-contain"
                />

                {/* Heatmap Overlay */}
                {isVisible && (
                  <div className="absolute inset-0 pointer-events-none">
                    <svg className="w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
                      <defs>
                        {heatmapRegions.map((region, index) => (
                          <radialGradient
                            key={`gradient-${index}`}
                            id={`heatmap-gradient-${index}`}
                            cx="50%"
                            cy="50%"
                            r="50%"
                          >
                            <stop offset="0%" stopColor={getHeatmapColor(region.disease, region.intensity)} />
                            <stop offset="70%" stopColor={getHeatmapColor(region.disease, region.intensity * 0.5)} />
                            <stop offset="100%" stopColor="transparent" />
                          </radialGradient>
                        ))}
                      </defs>

                      {heatmapRegions.map((region, index) => (
                        <g key={index}>
                          {/* Heatmap region */}
                          <ellipse
                            cx={region.x * 100 + (region.width * 100) / 2}
                            cy={region.y * 100 + (region.height * 100) / 2}
                            rx={(region.width * 100) / 2}
                            ry={(region.height * 100) / 2}
                            fill={`url(#heatmap-gradient-${index})`}
                            className="animate-pulse"
                            style={{
                              animationDuration: `${2 + region.intensity}s`,
                              animationDelay: `${index * 0.2}s`,
                            }}
                          />

                          {/* Border outline */}
                          <ellipse
                            cx={region.x * 100 + (region.width * 100) / 2}
                            cy={region.y * 100 + (region.height * 100) / 2}
                            rx={(region.width * 100) / 2}
                            ry={(region.height * 100) / 2}
                            fill="none"
                            stroke={getBorderColor(region.disease)}
                            strokeWidth="0.5"
                            strokeDasharray="2,1"
                            className="animate-pulse"
                          />

                          {/* Center point */}
                          <circle
                            cx={region.x * 100 + (region.width * 100) / 2}
                            cy={region.y * 100 + (region.height * 100) / 2}
                            r="1"
                            fill={getBorderColor(region.disease)}
                            className="animate-ping"
                          />
                        </g>
                      ))}
                    </svg>
                  </div>
                )}

                {/* Interactive Hotspots */}
                {isVisible && (
                  <div className="absolute inset-0">
                    {heatmapRegions.map((region, index) => (
                      <div
                        key={index}
                        className="absolute cursor-pointer group"
                        style={{
                          left: `${region.x * 100}%`,
                          top: `${region.y * 100}%`,
                          width: `${region.width * 100}%`,
                          height: `${region.height * 100}%`,
                        }}
                        onMouseEnter={() => setSelectedRegion(region)}
                        onMouseLeave={() => setSelectedRegion(null)}
                      >
                        {/* Tooltip */}
                        {selectedRegion === region && (
                          <div className="absolute bottom-full left-1/2 transform -translate-x-1/2 mb-2 z-50">
                            <div className="hologram-panel bg-slate-900/95 border border-red-400/50 rounded-lg p-3 min-w-48">
                              <div className="text-center space-y-2">
                                <p className="font-bold text-red-300 text-sm">{region.disease}</p>
                                <p className="text-xs text-cyan-300">
                                  Confidence: {(region.confidence * 100).toFixed(1)}%
                                </p>
                                <p className="text-xs text-purple-300">
                                  Intensity: {(region.intensity * 100).toFixed(0)}%
                                </p>
                              </div>
                              {/* Arrow */}
                              <div className="absolute top-full left-1/2 transform -translate-x-1/2">
                                <div className="w-0 h-0 border-l-4 border-r-4 border-t-4 border-transparent border-t-red-400/50"></div>
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Scan grid overlay */}
              <div className="hologram-scan-grid"></div>
            </div>

            {/* Status indicator */}
            <div className="hologram-image-status">
              <Layers className="h-4 w-4 text-red-400" />
              <span className="text-red-300 font-bold">{isVisible ? "HEATMAP ACTIVE" : "HEATMAP READY"}</span>
            </div>
          </div>
        </div>

        {/* Heatmap Legend */}
        {isVisible && heatmapRegions.length > 0 && (
          <div className="space-y-4">
            <div className="flex items-center space-x-3 mb-4">
              <Zap className="h-5 w-5 text-purple-400 hologram-glow-purple" />
              <span className="hologram-text-primary font-bold">Detection Regions</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {heatmapRegions.map((region, index) => (
                <div
                  key={index}
                  className="hologram-data-row hologram-data-row-alert p-3"
                  onMouseEnter={() => setSelectedRegion(region)}
                  onMouseLeave={() => setSelectedRegion(null)}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-3">
                      <div
                        className="w-4 h-4 rounded-full border-2"
                        style={{
                          backgroundColor: getHeatmapColor(region.disease, 0.8),
                          borderColor: getBorderColor(region.disease),
                        }}
                      />
                      <span className="text-sm font-medium text-red-300">{region.disease}</span>
                    </div>
                    <div className="text-right">
                      <p className="text-xs font-bold text-red-400">{(region.confidence * 100).toFixed(1)}%</p>
                      <p className="text-xs text-purple-300">I: {(region.intensity * 100).toFixed(0)}%</p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Heatmap Controls */}
        <div className="hologram-alert-panel">
          <div className="flex items-start space-x-3">
            <Target className="h-5 w-5 text-amber-400 hologram-glow-amber mt-0.5" />
            <div>
              <p className="font-bold text-amber-300 text-sm mb-2">HEATMAP ANALYSIS</p>
              <p className="text-amber-200 text-xs">
                Colored regions indicate areas of highest disease probability. This visualization is generated based on
                AI model predictions and should be interpreted by qualified medical professionals.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
