"use client"

import { useState, useEffect, useRef } from "react"
import { Brain, Zap, Activity, Cpu, Radio, Layers, Network } from "lucide-react"

interface NetworkNode {
  id: string
  x: number
  y: number
  z: number
  layer: number
  activation: number
  type: "input" | "hidden" | "output"
  label?: string
  processing: boolean
}

interface NetworkConnection {
  from: string
  to: string
  weight: number
  active: boolean
  dataFlow: number
}

interface NeuralNetworkVizProps {
  isProcessing: boolean
  analysisStage: string
  confidence: number
  detectedConditions: string[]
}

export function NeuralNetworkViz({
  isProcessing,
  analysisStage,
  confidence,
  detectedConditions,
}: NeuralNetworkVizProps) {
  const [nodes, setNodes] = useState<NetworkNode[]>([])
  const [connections, setConnections] = useState<NetworkConnection[]>([])
  const [processingWave, setProcessingWave] = useState(0)
  const [activeLayer, setActiveLayer] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const animationRef = useRef<number>()

  // Initialize neural network structure
  useEffect(() => {
    const networkNodes: NetworkNode[] = []
    const networkConnections: NetworkConnection[] = []

    // Input layer (image features)
    const inputLabels = ["Edges", "Textures", "Shapes", "Density", "Contrast"]
    for (let i = 0; i < 5; i++) {
      networkNodes.push({
        id: `input-${i}`,
        x: 50,
        y: 100 + i * 80,
        z: 0,
        layer: 0,
        activation: 0,
        type: "input",
        label: inputLabels[i],
        processing: false,
      })
    }

    // Hidden layers
    const layerSizes = [8, 12, 16, 12, 8]
    for (let layer = 0; layer < layerSizes.length; layer++) {
      const layerSize = layerSizes[layer]
      const startY = 150 - (layerSize * 30) / 2

      for (let i = 0; i < layerSize; i++) {
        networkNodes.push({
          id: `hidden-${layer}-${i}`,
          x: 200 + layer * 120,
          y: startY + i * 30,
          z: layer * 20,
          layer: layer + 1,
          activation: 0,
          type: "hidden",
          processing: false,
        })
      }
    }

    // Output layer (conditions)
    const outputLabels = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Edema", "Normal"]
    for (let i = 0; i < 5; i++) {
      networkNodes.push({
        id: `output-${i}`,
        x: 850,
        y: 100 + i * 80,
        z: 100,
        layer: 6,
        activation: 0,
        type: "output",
        label: outputLabels[i],
        processing: false,
      })
    }

    // Create connections
    networkNodes.forEach((fromNode) => {
      networkNodes.forEach((toNode) => {
        if (toNode.layer === fromNode.layer + 1) {
          networkConnections.push({
            from: fromNode.id,
            to: toNode.id,
            weight: Math.random() * 2 - 1,
            active: false,
            dataFlow: 0,
          })
        }
      })
    })

    setNodes(networkNodes)
    setConnections(networkConnections)
  }, [])

  // Animation loop
  useEffect(() => {
    if (!isProcessing) return

    const animate = () => {
      setProcessingWave((prev) => (prev + 0.05) % (Math.PI * 2))
      setActiveLayer((prev) => {
        const newLayer = Math.floor((Date.now() / 500) % 7)
        return newLayer
      })

      // Update node activations
      setNodes((prevNodes) =>
        prevNodes.map((node) => {
          let newActivation = node.activation
          let processing = false

          if (isProcessing) {
            // Simulate data flow through layers
            const layerProgress = (Date.now() / 1000) % 7

            if (node.layer <= layerProgress) {
              newActivation = Math.sin(Date.now() / 1000 + node.y / 100) * 0.5 + 0.5
              processing = node.layer === Math.floor(layerProgress)
            }

            // Special activation for detected conditions
            if (node.type === "output" && node.label) {
              if (detectedConditions.includes(node.label)) {
                newActivation = Math.max(newActivation, 0.8 + Math.sin(Date.now() / 300) * 0.2)
              }
            }
          }

          return {
            ...node,
            activation: newActivation,
            processing,
          }
        }),
      )

      // Update connections
      setConnections((prevConnections) =>
        prevConnections.map((conn) => {
          const fromNode = nodes.find((n) => n.id === conn.from)
          const toNode = nodes.find((n) => n.id === conn.to)

          if (!fromNode || !toNode) return conn

          const active = isProcessing && fromNode.activation > 0.3 && toNode.layer <= activeLayer + 1
          const dataFlow = active ? Math.sin(Date.now() / 200 + Math.random()) * 0.5 + 0.5 : 0

          return {
            ...conn,
            active,
            dataFlow,
          }
        }),
      )

      animationRef.current = requestAnimationFrame(animate)
    }

    animationRef.current = requestAnimationFrame(animate)

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current)
      }
    }
  }, [isProcessing, activeLayer, nodes, detectedConditions])

  return (
    <div className="hologram-panel neural-network-container">
      <div className="hologram-panel-header">
        <div className="flex items-center justify-between w-full">
          <div className="flex items-center space-x-3">
            <div className="hologram-icon-small neural-icon">
              <Brain className="h-6 w-6 text-cyan-400 hologram-glow-cyan" />
            </div>
            <span className="hologram-text-primary font-bold text-xl">Neural Network Processing</span>
          </div>
          <div className="flex items-center space-x-4">
            <div className="neural-status-indicator">
              <Activity className={`h-4 w-4 ${isProcessing ? "animate-pulse text-green-400" : "text-gray-400"}`} />
              <span className={`text-sm font-medium ${isProcessing ? "text-green-300" : "text-gray-400"}`}>
                {isProcessing ? "PROCESSING" : "STANDBY"}
              </span>
            </div>
            <div className="neural-confidence-display">
              <span className="text-sm text-cyan-300">CONF: {(confidence * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>
      </div>

      <div className="hologram-panel-content">
        {/* Analysis Stage Display */}
        <div className="neural-stage-display">
          <div className="flex items-center space-x-3 mb-4">
            <Layers className="h-5 w-5 text-purple-400 hologram-glow-purple" />
            <span className="hologram-text-secondary font-medium">Current Stage:</span>
            <span className="hologram-text-primary font-bold">{analysisStage}</span>
          </div>
          <div className="neural-stage-progress">
            <div className="neural-stage-bar" style={{ width: `${(activeLayer / 6) * 100}%` }}></div>
          </div>
        </div>

        {/* 3D Neural Network Visualization */}
        <div className="neural-network-3d">
          <svg
            width="900"
            height="500"
            className="neural-svg"
            style={{ transform: `perspective(1000px) rotateX(10deg) rotateY(5deg)` }}
          >
            {/* Background grid */}
            <defs>
              <pattern id="neural-grid" width="50" height="50" patternUnits="userSpaceOnUse">
                <path d="M 50 0 L 0 0 0 50" fill="none" stroke="rgba(6, 182, 212, 0.1)" strokeWidth="1" />
              </pattern>

              {/* Glowing filters */}
              <filter id="neural-glow" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="3" result="coloredBlur" />
                <feMerge>
                  <feMergeNode in="coloredBlur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>

              <filter id="connection-glow" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="2" result="coloredBlur" />
                <feMerge>
                  <feMergeNode in="coloredBlur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Background */}
            <rect width="900" height="500" fill="url(#neural-grid)" opacity="0.3" />

            {/* Layer labels */}
            <text x="50" y="30" className="neural-layer-label" textAnchor="middle">
              INPUT
            </text>
            <text x="260" y="30" className="neural-layer-label" textAnchor="middle">
              CONV1
            </text>
            <text x="380" y="30" className="neural-layer-label" textAnchor="middle">
              CONV2
            </text>
            <text x="500" y="30" className="neural-layer-label" textAnchor="middle">
              CONV3
            </text>
            <text x="620" y="30" className="neural-layer-label" textAnchor="middle">
              DENSE1
            </text>
            <text x="740" y="30" className="neural-layer-label" textAnchor="middle">
              DENSE2
            </text>
            <text x="850" y="30" className="neural-layer-label" textAnchor="middle">
              OUTPUT
            </text>

            {/* Connections */}
            {connections.map((conn, index) => {
              const fromNode = nodes.find((n) => n.id === conn.from)
              const toNode = nodes.find((n) => n.id === conn.to)

              if (!fromNode || !toNode) return null

              const opacity = conn.active ? conn.dataFlow : 0.1
              const strokeWidth = conn.active ? 2 + conn.dataFlow * 2 : 1
              const color = conn.active ? `rgba(6, 182, 212, ${opacity})` : `rgba(71, 85, 105, ${opacity})`

              return (
                <line
                  key={index}
                  x1={fromNode.x}
                  y1={fromNode.y}
                  x2={toNode.x}
                  y2={toNode.y}
                  stroke={color}
                  strokeWidth={strokeWidth}
                  filter={conn.active ? "url(#connection-glow)" : "none"}
                  className="neural-connection"
                >
                  {conn.active && (
                    <animate attributeName="stroke-dasharray" values="0,10;10,0" dur="0.5s" repeatCount="indefinite" />
                  )}
                </line>
              )
            })}

            {/* Data flow particles */}
            {connections
              .filter((c) => c.active)
              .map((conn, index) => {
                const fromNode = nodes.find((n) => n.id === conn.from)
                const toNode = nodes.find((n) => n.id === conn.to)

                if (!fromNode || !toNode) return null

                return (
                  <circle
                    key={`particle-${index}`}
                    r="3"
                    fill="rgba(6, 182, 212, 0.8)"
                    filter="url(#neural-glow)"
                    className="neural-particle"
                  >
                    <animateMotion
                      dur="1s"
                      repeatCount="indefinite"
                      path={`M ${fromNode.x} ${fromNode.y} L ${toNode.x} ${toNode.y}`}
                    />
                  </circle>
                )
              })}

            {/* Nodes */}
            {nodes.map((node) => {
              const radius = node.type === "input" || node.type === "output" ? 8 : 6
              const baseColor =
                node.type === "input"
                  ? "rgba(34, 197, 94, "
                  : node.type === "output"
                    ? "rgba(239, 68, 68, "
                    : "rgba(6, 182, 212, "

              const opacity = 0.3 + node.activation * 0.7
              const glowIntensity = node.processing ? 1 : node.activation

              return (
                <g key={node.id}>
                  {/* Node glow */}
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={radius + 4}
                    fill={`${baseColor}${glowIntensity * 0.3})`}
                    filter="url(#neural-glow)"
                    className={node.processing ? "neural-node-processing" : ""}
                  />

                  {/* Main node */}
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={radius}
                    fill={`${baseColor}${opacity})`}
                    stroke={`${baseColor}0.8)`}
                    strokeWidth="2"
                    filter="url(#neural-glow)"
                    className="neural-node"
                  />

                  {/* Processing pulse */}
                  {node.processing && (
                    <circle
                      cx={node.x}
                      cy={node.y}
                      r={radius}
                      fill="none"
                      stroke="rgba(6, 182, 212, 0.8)"
                      strokeWidth="2"
                      className="neural-pulse-ring"
                    >
                      <animate
                        attributeName="r"
                        values={`${radius};${radius + 15};${radius}`}
                        dur="1s"
                        repeatCount="indefinite"
                      />
                      <animate attributeName="stroke-opacity" values="0.8;0;0.8" dur="1s" repeatCount="indefinite" />
                    </circle>
                  )}

                  {/* Node labels */}
                  {node.label && (
                    <text
                      x={node.type === "input" ? node.x - 30 : node.x + 30}
                      y={node.y + 4}
                      className="neural-node-label"
                      textAnchor={node.type === "input" ? "end" : "start"}
                    >
                      {node.label}
                    </text>
                  )}

                  {/* Activation value */}
                  {node.activation > 0.5 && (
                    <text x={node.x} y={node.y - 15} className="neural-activation-value" textAnchor="middle">
                      {(node.activation * 100).toFixed(0)}%
                    </text>
                  )}
                </g>
              )
            })}

            {/* Processing wave effect */}
            {isProcessing && (
              <line
                x1={50 + Math.sin(processingWave) * 800}
                y1="0"
                x2={50 + Math.sin(processingWave) * 800}
                y2="500"
                stroke="rgba(6, 182, 212, 0.5)"
                strokeWidth="3"
                filter="url(#neural-glow)"
                className="neural-processing-wave"
              />
            )}
          </svg>

          {/* 3D Layer visualization */}
          <div className="neural-layers-3d">
            {[0, 1, 2, 3, 4, 5, 6].map((layer) => (
              <div
                key={layer}
                className={`neural-layer-3d ${layer === activeLayer ? "active" : ""}`}
                style={{
                  left: `${50 + layer * 120}px`,
                  transform: `translateZ(${layer * 20}px)`,
                }}
              >
                <div className="neural-layer-plane"></div>
                {layer === activeLayer && <div className="neural-layer-pulse"></div>}
              </div>
            ))}
          </div>
        </div>

        {/* Network Statistics */}
        <div className="neural-stats-grid">
          <div className="neural-stat-card">
            <div className="flex items-center space-x-2">
              <Network className="h-4 w-4 text-cyan-400" />
              <span className="text-sm hologram-text-secondary">Nodes</span>
            </div>
            <span className="text-lg font-bold hologram-text-primary">{nodes.length}</span>
          </div>

          <div className="neural-stat-card">
            <div className="flex items-center space-x-2">
              <Zap className="h-4 w-4 text-purple-400" />
              <span className="text-sm hologram-text-secondary">Connections</span>
            </div>
            <span className="text-lg font-bold hologram-text-primary">{connections.length}</span>
          </div>

          <div className="neural-stat-card">
            <div className="flex items-center space-x-2">
              <Cpu className="h-4 w-4 text-blue-400" />
              <span className="text-sm hologram-text-secondary">Active Layer</span>
            </div>
            <span className="text-lg font-bold hologram-text-primary">{activeLayer + 1}/7</span>
          </div>

          <div className="neural-stat-card">
            <div className="flex items-center space-x-2">
              <Radio className="h-4 w-4 text-green-400" />
              <span className="text-sm hologram-text-secondary">Throughput</span>
            </div>
            <span className="text-lg font-bold hologram-text-primary">{isProcessing ? "2.4 GFLOPS" : "0 GFLOPS"}</span>
          </div>
        </div>

        {/* Detected Conditions Display */}
        {detectedConditions.length > 0 && (
          <div className="neural-detections">
            <h4 className="hologram-text-primary font-bold mb-3">Active Detections</h4>
            <div className="flex flex-wrap gap-2">
              {detectedConditions.map((condition, index) => (
                <div key={index} className="neural-detection-badge">
                  <span>{condition}</span>
                  <div className="neural-detection-pulse"></div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
