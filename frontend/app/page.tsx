"use client"

import { useState, useEffect } from "react"
import type React from "react"

import {
  Upload,
  FileImage,
  Activity,
  AlertCircle,
  CheckCircle,
  Brain,
  Stethoscope,
  Zap,
  Shield,
  Award,
  TrendingUp,
  Sparkles,
  Scan,
  Cpu,
  Radio,
} from "lucide-react"
import { Progress } from "@/components/ui/progress"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { FeedbackDialog } from "@/components/feedback-dialog"
import { LoadingSpinner } from "@/components/loading-spinner"
import { NeuralNetworkViz } from "@/components/neural-network-viz"
import { HeatmapOverlay } from "@/components/heatmap-overlay"

interface PredictionResult {
  disease: string
  probability: number
  predicted: boolean
  confidence: number
}

interface AnalysisResult {
  status: string
  primary_finding: string
  detailed_results: PredictionResult[]
  num_abnormalities: number
  error?: string
}

export default function ChestXrayAnalyzer() {
  const [mounted, setMounted] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [showFeedback, setShowFeedback] = useState(false)
  const [analysisStage, setAnalysisStage] = useState("Standby")
  const [showNeuralViz, setShowNeuralViz] = useState(false)
  const [showHeatmap, setShowHeatmap] = useState(false)

  useEffect(() => {
    setMounted(true)
  }, [])

  // Analysis stage simulation
  useEffect(() => {
    if (!isAnalyzing) {
      setAnalysisStage("Standby")
      return
    }

    const stages = [
      "Image Preprocessing",
      "Feature Extraction",
      "Convolutional Layer 1",
      "Convolutional Layer 2",
      "Convolutional Layer 3",
      "Dense Layer Processing",
      "Classification Output",
      "Confidence Calculation",
    ]

    let currentStage = 0
    const stageInterval = setInterval(() => {
      if (currentStage < stages.length) {
        setAnalysisStage(stages[currentStage])
        currentStage++
      } else {
        clearInterval(stageInterval)
      }
    }, 1000)

    return () => clearInterval(stageInterval)
  }, [isAnalyzing])

  if (!mounted) {
    return <LoadingSpinner />
  }

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file) {
      setSelectedFile(file)
      setResult(null)
      const url = URL.createObjectURL(file)
      setPreviewUrl(url)
    }
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return

    setIsAnalyzing(true)
    setShowNeuralViz(true)
    const formData = new FormData()
    formData.append("file", selectedFile)

    try {
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData,
      })

      const data = await response.json()

      // Add heatmap data to detailed_results for the HeatmapOverlay component
      if (data.heatmap_regions) {
        data.detailed_results.heatmap_regions = data.heatmap_regions
      }

      setResult(data)
    } catch (error) {
      setResult({
        status: "Error",
        primary_finding: "Analysis Failed",
        detailed_results: [],
        num_abnormalities: 0,
        error: "Failed to connect to analysis server",
      })
    } finally {
      setIsAnalyzing(false)
    }
  }

  const resetAnalysis = () => {
    setSelectedFile(null)
    setPreviewUrl(null)
    setResult(null)
    setShowNeuralViz(false)
    setAnalysisStage("Standby")
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
  }

  const getStatusColor = (status: string) => {
    if (status.includes("No Significant")) return "text-emerald-400"
    if (status.includes("Abnormalities")) return "text-amber-400"
    return "text-red-400"
  }

  const getStatusIcon = (status: string) => {
    if (status.includes("No Significant"))
      return <CheckCircle className="h-6 w-6 text-emerald-400 hologram-glow-green" />
    if (status.includes("Abnormalities")) return <AlertCircle className="h-6 w-6 text-amber-400 hologram-glow-amber" />
    return <AlertCircle className="h-6 w-6 text-red-400 hologram-glow-red" />
  }

  const getStatusBadge = (status: string) => {
    if (status.includes("No Significant")) return "hologram-badge-green"
    if (status.includes("Abnormalities")) return "hologram-badge-amber"
    return "hologram-badge-red"
  }

  const getDetectedConditions = () => {
    if (!result) return []
    return result.detailed_results.filter((r) => r.predicted).map((r) => r.disease)
  }

  const getOverallConfidence = () => {
    if (!result) return 0
    const predictions = result.detailed_results.filter((r) => r.predicted)
    if (predictions.length === 0) return 0.95 // High confidence for normal
    return predictions.reduce((sum, p) => sum + p.probability, 0) / predictions.length
  }

  return (
    <div className="min-h-screen relative overflow-hidden hologram-container">
      {/* Static Grid Background */}
      <div className="fixed inset-0 -z-10">
        {/* Base solid background */}
        <div className="absolute inset-0 bg-slate-900"></div>

        {/* Static holographic grid */}
        <div className="absolute inset-0 hologram-grid"></div>
      </div>

      {/* Header */}
      <header className="relative hologram-panel border-b border-cyan-400/30 sticky top-0 z-50">
        <div className="absolute inset-0 hologram-panel-bg"></div>
        <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-4">
              <div className="relative hologram-icon-container">
                <div className="hologram-core-icon">
                  <Brain className="h-8 w-8 text-cyan-400" />
                </div>
                <div className="hologram-pulse-ring"></div>
                <div className="hologram-orbit-ring">
                  <div className="hologram-orbit-dot"></div>
                </div>
                <Cpu className="absolute -top-2 -right-2 h-4 w-4 text-blue-400 hologram-glow-blue" />
                <Radio className="absolute -bottom-2 -left-2 h-4 w-4 text-purple-400 hologram-glow-purple" />
              </div>
              <div>
                <h1 className="text-3xl font-bold hologram-text-primary">ChestXray AI Analyzer</h1>
                <p className="text-cyan-300 font-medium flex items-center space-x-2 hologram-text-secondary">
                  <Sparkles className="h-4 w-4 text-purple-400 hologram-glow-purple" />
                  <span>Neural Network Diagnostic System v3.7.2</span>
                </p>
              </div>
            </div>
            <div className="hidden md:flex items-center space-x-6">
              <div className="hologram-status-badge">
                <Shield className="h-4 w-4 text-green-400" />
                <span className="font-medium text-green-300">SECURE</span>
              </div>
              <div className="hologram-status-badge">
                <Award className="h-4 w-4 text-blue-400" />
                <span className="font-medium text-blue-300">CERTIFIED</span>
              </div>
              <button onClick={() => setShowNeuralViz(!showNeuralViz)} className="hologram-button-small">
                {showNeuralViz ? "HIDE NEURAL VIZ" : "SHOW NEURAL VIZ"}
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* Neural Network Visualization */}
        {showNeuralViz && (
          <div className="mb-8">
            <NeuralNetworkViz
              isProcessing={isAnalyzing}
              analysisStage={analysisStage}
              confidence={getOverallConfidence()}
              detectedConditions={getDetectedConditions()}
            />
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Upload Section */}
          <div className="space-y-8">
            <div className="hologram-panel">
              <div className="hologram-panel-header">
                <div className="flex items-center space-x-3">
                  <div className="hologram-icon-small">
                    <Upload className="h-5 w-5 text-cyan-400" />
                  </div>
                  <span className="hologram-text-primary font-bold text-xl">Medical Image Upload</span>
                </div>
                <div className="hologram-panel-corner-lights">
                  <div className="hologram-corner-light top-left"></div>
                  <div className="hologram-corner-light top-right"></div>
                  <div className="hologram-corner-light bottom-left"></div>
                  <div className="hologram-corner-light bottom-right"></div>
                </div>
              </div>

              <div className="hologram-panel-content space-y-6">
                <p className="text-cyan-300 text-base hologram-text-secondary">
                  Upload chest X-ray for AI-powered analysis
                </p>

                <div className="relative group">
                  <div className="hologram-upload-zone">
                    <input
                      type="file"
                      accept=".png,.jpg,.jpeg,.dcm,.dicom"
                      onChange={handleFileSelect}
                      className="hidden"
                      id="file-upload"
                    />
                    <label htmlFor="file-upload" className="cursor-pointer">
                      <div className="relative">
                        <FileImage className="h-16 w-16 text-cyan-400 mx-auto mb-4 hologram-glow-cyan group-hover:scale-110 transition-all duration-300" />
                      </div>
                      <p className="text-xl font-semibold hologram-text-primary mb-2">
                        {selectedFile ? selectedFile.name : "Initialize Medical Scan"}
                      </p>
                      <p className="text-cyan-300 hologram-text-secondary">Deploy imaging protocol</p>
                    </label>
                  </div>
                </div>

                {previewUrl && (
                  <div className="relative group">
                    <div className="hologram-image-container">
                      <div className="hologram-image-frame">
                        <img
                          src={previewUrl || "/placeholder.svg"}
                          alt="X-ray preview"
                          className="w-full h-80 object-contain"
                        />
                        <div className="hologram-scan-grid"></div>
                      </div>
                      <div className="hologram-image-status">
                        <Scan className="h-4 w-4 text-green-400" />
                        <span className="text-green-300 font-bold">SCAN READY</span>
                      </div>
                    </div>
                  </div>
                )}

                <div className="flex space-x-4">
                  <button
                    onClick={handleAnalyze}
                    disabled={!selectedFile || isAnalyzing}
                    className="flex-1 hologram-button-primary"
                  >
                    <div className="hologram-button-content">
                      {isAnalyzing ? (
                        <>
                          <Activity className="h-5 w-5 mr-3 hologram-glow-cyan" />
                          <span>ANALYZING...</span>
                        </>
                      ) : (
                        <>
                          <Stethoscope className="h-5 w-5 mr-3 hologram-glow-cyan" />
                          <span>INITIATE SCAN</span>
                        </>
                      )}
                    </div>
                  </button>
                  <button onClick={resetAnalysis} className="hologram-button-secondary">
                    <span>RESET</span>
                  </button>
                </div>
              </div>
            </div>

            {/* Features Panel */}
            <div className="hologram-panel">
              <div className="hologram-panel-header">
                <div className="flex items-center space-x-3">
                  <div className="hologram-icon-small">
                    <Zap className="h-6 w-6 text-purple-400" />
                  </div>
                  <span className="hologram-text-primary font-bold text-xl">Neural Network Specs</span>
                </div>
              </div>

              <div className="hologram-panel-content space-y-6">
                <div className="grid grid-cols-1 gap-4">
                  {[
                    {
                      icon: Brain,
                      title: "EfficientNet Core",
                      desc: "Deep learning architecture",
                      color: "blue",
                      status: "ACTIVE",
                    },
                    {
                      icon: TrendingUp,
                      title: "Multi-Pathology Detection",
                      desc: "14 simultaneous condition analysis",
                      color: "emerald",
                      status: "ONLINE",
                    },
                    {
                      icon: Award,
                      title: "Confidence Matrix",
                      desc: "Real-time uncertainty quantification",
                      color: "purple",
                      status: "READY",
                    },
                  ].map((feature, index) => (
                    <div key={index} className="hologram-feature-card">
                      <div className="flex items-start space-x-4">
                        <div className={`hologram-icon-feature hologram-glow-${feature.color}`}>
                          <feature.icon className={`h-5 w-5 text-${feature.color}-400`} />
                        </div>
                        <div className="flex-1">
                          <div className="flex items-center justify-between mb-2">
                            <p className="font-bold hologram-text-primary">{feature.title}</p>
                            <span className={`hologram-status-indicator hologram-status-${feature.color}`}>
                              {feature.status}
                            </span>
                          </div>
                          <p className="text-sm hologram-text-secondary">{feature.desc}</p>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Results Section */}
          <div className="space-y-8">
            {result && (
              <>
                {result.error ? (
                  <div className="hologram-panel hologram-panel-error">
                    <div className="hologram-panel-content">
                      <div className="flex items-center space-x-3">
                        <AlertCircle className="h-5 w-5 text-red-400 hologram-glow-red" />
                        <span className="text-red-300 font-medium">{result.error}</span>
                      </div>
                    </div>
                  </div>
                ) : (
                  <>
                    {/* Status Panel */}
                    <div className="hologram-panel">
                      <div className="hologram-panel-header">
                        <div className="flex items-center justify-between w-full">
                          <div className="flex items-center space-x-3">
                            {getStatusIcon(result.status)}
                            <span className="hologram-text-primary font-bold text-xl">Diagnostic Results</span>
                          </div>
                          <button onClick={() => setShowFeedback(true)} className="hologram-button-small">
                            FEEDBACK
                          </button>
                        </div>
                      </div>

                      <div className="hologram-panel-content space-y-6">
                        <div className="space-y-4">
                          <div className={`hologram-status-display ${getStatusBadge(result.status)}`}>
                            <span className="text-lg font-bold">{result.status}</span>
                          </div>

                          <div className="hologram-finding-display">
                            <p className="text-sm hologram-text-secondary mb-2 font-medium">PRIMARY FINDING</p>
                            <p className="text-xl font-bold hologram-text-primary">{result.primary_finding}</p>
                          </div>
                        </div>

                        {result.num_abnormalities > 0 && (
                          <div className="hologram-alert-panel">
                            <div className="flex items-start space-x-3">
                              <AlertCircle className="h-6 w-6 text-amber-400 hologram-glow-amber mt-0.5" />
                              <div>
                                <p className="font-bold text-amber-300 text-lg">
                                  {result.num_abnormalities} ANOMAL{result.num_abnormalities === 1 ? "Y" : "IES"}{" "}
                                  DETECTED
                                </p>
                                <p className="text-amber-200 mt-2">
                                  Recommend immediate consultation with medical specialist
                                </p>
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Analysis Panel */}
                    <div className="hologram-panel">
                      <div className="hologram-panel-header">
                        <span className="hologram-text-primary font-bold text-xl">Neural Analysis Matrix</span>
                      </div>

                      <div className="hologram-panel-content">
                        <div className="hologram-tabs">
                          <Tabs defaultValue="all" className="w-full">
                            <TabsList className="hologram-tabs-list">
                              <TabsTrigger value="all" className="hologram-tab">
                                ALL DATA
                              </TabsTrigger>
                              <TabsTrigger value="positive" className="hologram-tab">
                                DETECTED
                              </TabsTrigger>
                              <TabsTrigger value="high-confidence" className="hologram-tab">
                                HIGH CONF
                              </TabsTrigger>
                            </TabsList>

                            <TabsContent value="all" className="space-y-4 mt-6">
                              {result.detailed_results.map((item, index) => (
                                <div key={index} className="hologram-data-row">
                                  <div className="flex items-center justify-between mb-3">
                                    <div className="flex items-center space-x-3">
                                      <span className="font-bold hologram-text-primary">{item.disease}</span>
                                      {item.predicted && (
                                        <div className="hologram-detection-badge">
                                          <span>DETECTED</span>
                                        </div>
                                      )}
                                    </div>
                                    <span className="text-lg font-bold hologram-text-accent">
                                      {(item.probability * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                  <div className="hologram-progress-container">
                                    <Progress value={item.probability * 100} className="hologram-progress-bar" />
                                  </div>
                                </div>
                              ))}
                            </TabsContent>

                            <TabsContent value="positive" className="space-y-4 mt-6">
                              {result.detailed_results
                                .filter((item) => item.predicted)
                                .map((item, index) => (
                                  <div key={index} className="hologram-data-row hologram-data-row-alert">
                                    <div className="flex items-center justify-between mb-3">
                                      <div className="flex items-center space-x-3">
                                        <span className="font-bold text-red-300">{item.disease}</span>
                                        <div className="hologram-detection-badge">
                                          <span>DETECTED</span>
                                        </div>
                                      </div>
                                      <span className="text-lg font-bold text-red-400">
                                        {(item.probability * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                    <div className="hologram-progress-container">
                                      <Progress
                                        value={item.probability * 100}
                                        className="hologram-progress-bar-alert"
                                      />
                                    </div>
                                  </div>
                                ))}
                              {result.detailed_results.filter((item) => item.predicted).length === 0 && (
                                <div className="hologram-no-data">
                                  <CheckCircle className="h-20 w-20 text-emerald-400 mx-auto mb-6 hologram-glow-green" />
                                  <p className="text-2xl font-bold text-emerald-300">NO ANOMALIES DETECTED</p>
                                  <p className="text-emerald-400 mt-2 text-lg">
                                    Scan shows normal chest X-ray patterns
                                  </p>
                                </div>
                              )}
                            </TabsContent>

                            <TabsContent value="high-confidence" className="space-y-4 mt-6">
                              {result.detailed_results
                                .filter((item) => item.probability > 0.7)
                                .map((item, index) => (
                                  <div key={index} className="hologram-data-row hologram-data-row-high">
                                    <div className="flex items-center justify-between mb-3">
                                      <div className="flex items-center space-x-3">
                                        <span className="font-bold text-blue-300">{item.disease}</span>
                                        {item.predicted && (
                                          <div className="hologram-detection-badge hologram-detection-badge-high">
                                            <span>HIGH CONF</span>
                                          </div>
                                        )}
                                      </div>
                                      <span className="text-lg font-bold text-blue-400">
                                        {(item.probability * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                    <div className="hologram-progress-container">
                                      <Progress value={item.probability * 100} className="hologram-progress-bar-high" />
                                    </div>
                                  </div>
                                ))}
                              {result.detailed_results.filter((item) => item.probability > 0.7).length === 0 && (
                                <div className="hologram-no-data">
                                  <TrendingUp className="h-20 w-20 text-gray-400 mx-auto mb-6" />
                                  <p className="text-2xl font-bold text-gray-400">NO HIGH-CONFIDENCE PREDICTIONS</p>
                                  <p className="text-gray-500 mt-2 text-lg">
                                    All predictions below 70% confidence threshold
                                  </p>
                                </div>
                              )}
                            </TabsContent>
                          </Tabs>
                        </div>
                      </div>
                    </div>
                    {/* Heatmap Visualization */}
                    {previewUrl &&
                      result &&
                      !result.error &&
                      result.detailed_results.filter((r) => r.predicted).length > 0 && (
                        <HeatmapOverlay
                          imageUrl={previewUrl}
                          detectedConditions={result.detailed_results}
                          isVisible={showHeatmap}
                          onToggleVisibility={() => setShowHeatmap(!showHeatmap)}
                        />
                      )}
                  </>
                )}
              </>
            )}

            {!result && !isAnalyzing && (
              <div className="hologram-panel hologram-panel-standby">
                <div className="hologram-panel-content py-20 text-center">
                  <div className="relative">
                    <Activity className="h-24 w-24 text-cyan-400 mx-auto mb-8 hologram-glow-cyan" />
                  </div>
                  <p className="text-3xl font-bold hologram-text-primary mb-4">SYSTEM READY</p>
                  <p className="hologram-text-secondary text-xl max-w-md mx-auto">
                    Neural network standing by for medical image analysis
                  </p>
                  <div className="hologram-standby-indicators">
                    <div className="hologram-indicator active"></div>
                    <div className="hologram-indicator active"></div>
                    <div className="hologram-indicator active"></div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Disclaimer */}
        <div className="mt-20">
          <div className="hologram-panel hologram-panel-warning">
            <div className="hologram-panel-content">
              <div className="flex items-start space-x-3">
                <Shield className="h-6 w-6 text-blue-400 hologram-glow-blue mt-1" />
                <div>
                  <p className="text-blue-300 font-medium text-base">
                    <strong className="text-blue-200">MEDICAL DISCLAIMER:</strong> This AI diagnostic system is designed
                    for educational and research purposes only. Neural network predictions should never replace
                    professional medical diagnosis or clinical decision-making. Always consult qualified healthcare
                    professionals for accurate medical assessment.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* Feedback Dialog */}
      {showFeedback && selectedFile && result && (
        <FeedbackDialog
          isOpen={showFeedback}
          onClose={() => setShowFeedback(false)}
          selectedFile={selectedFile}
          result={result}
        />
      )}
    </div>
  )
}
