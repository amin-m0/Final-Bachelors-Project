"use client"

import { useState, useEffect } from "react"
import { Send, AlertCircle, CheckCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Checkbox } from "@/components/ui/checkbox"
import { Textarea } from "@/components/ui/textarea"
import { Label } from "@/components/ui/label"
import { useToast } from "@/hooks/use-toast"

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
}

interface FeedbackDialogProps {
  isOpen: boolean
  onClose: () => void
  selectedFile: File
  result: AnalysisResult
}

const DISEASE_OPTIONS = [
  "Atelectasis",
  "Cardiomegaly",
  "Consolidation",
  "Edema",
  "Effusion",
  "Emphysema",
  "Fibrosis",
  "Hernia",
  "Infiltration",
  "Mass",
  "Nodule",
  "Pneumonia",
  "Pneumothorax",
  "Pleural_Thickening",
]

export function FeedbackDialog({ isOpen, onClose, selectedFile, result }: FeedbackDialogProps) {
  const [mounted, setMounted] = useState(false)
  const [selectedDiseases, setSelectedDiseases] = useState<string[]>([])
  const [comments, setComments] = useState("")
  const [isSubmitting, setIsSubmitting] = useState(false)
  const { toast } = useToast()

  useEffect(() => {
    setMounted(true)
  }, [])

  if (!mounted) {
    return null
  }

  const handleDiseaseToggle = (disease: string) => {
    setSelectedDiseases((prev) => (prev.includes(disease) ? prev.filter((d) => d !== disease) : [...prev, disease]))
  }

  const handleSubmit = async () => {
    if (selectedDiseases.length === 0) {
      toast({
        title: "Please select conditions",
        description: "Select at least one condition or 'Normal' if no abnormalities are present.",
        variant: "destructive",
      })
      return
    }

    setIsSubmitting(true)

    const formData = new FormData()
    formData.append("file", selectedFile)
    formData.append("actual_labels", selectedDiseases.join("|"))

    const predictedLabels = result.detailed_results
      .filter((r) => r.predicted)
      .map((r) => r.disease)
      .join("|")
    formData.append("predicted_labels", predictedLabels)

    try {
      const response = await fetch("http://127.0.0.1:5000/feedback", {
        method: "POST",
        body: formData,
      })

      if (response.ok) {
        toast({
          title: "Feedback submitted successfully",
          description: "Thank you for helping improve our AI model!",
        })
        onClose()
      } else {
        throw new Error("Failed to submit feedback")
      }
    } catch (error) {
      toast({
        title: "Submission failed",
        description: "Please try again later.",
        variant: "destructive",
      })
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <Dialog open={isOpen} onOpenChange={onClose}>
      <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto bg-white/95 backdrop-blur-lg border-0 shadow-2xl">
        <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-blue-500 to-indigo-500"></div>
        <DialogHeader className="pb-6">
          <DialogTitle className="text-2xl font-bold bg-gradient-to-r from-gray-900 to-gray-600 bg-clip-text text-transparent">
            Provide Expert Feedback
          </DialogTitle>
          <DialogDescription className="text-gray-600 text-base">
            Help us improve the AI model by providing the correct diagnosis for this chest X-ray image.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-8">
          {/* Enhanced Prediction Summary */}
          <div className="bg-gradient-to-r from-gray-50 to-blue-50 p-6 rounded-2xl border border-gray-200">
            <h4 className="font-bold text-lg mb-4 flex items-center space-x-2">
              <AlertCircle className="h-5 w-5 text-blue-600" />
              <span>AI Prediction Summary</span>
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <p className="text-sm text-gray-600 mb-1">Status</p>
                <p className="font-semibold text-gray-900">{result.status}</p>
              </div>
              <div>
                <p className="text-sm text-gray-600 mb-1">Primary Finding</p>
                <p className="font-semibold text-gray-900">{result.primary_finding}</p>
              </div>
            </div>
            {result.detailed_results.filter((r) => r.predicted).length > 0 && (
              <div className="mt-4">
                <p className="text-sm font-semibold text-gray-700 mb-2">Detected Conditions:</p>
                <div className="flex flex-wrap gap-2">
                  {result.detailed_results
                    .filter((r) => r.predicted)
                    .map((r) => (
                      <span
                        key={r.disease}
                        className="inline-flex items-center px-3 py-1 rounded-full text-sm bg-red-100 text-red-800 border border-red-200"
                      >
                        {r.disease} ({(r.probability * 100).toFixed(1)}%)
                      </span>
                    ))}
                </div>
              </div>
            )}
          </div>

          {/* Enhanced Diagnosis Selection */}
          <div>
            <Label className="text-lg font-bold text-gray-900 mb-4 block">
              What is the correct diagnosis? (Select all that apply)
            </Label>
            <p className="text-gray-600 mb-6">
              Select "Normal" if no abnormalities are present, or choose the specific conditions you can identify.
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {/* Enhanced Normal option */}
              <div className="flex items-center space-x-3 p-4 border-2 rounded-xl hover:bg-emerald-50 hover:border-emerald-300 transition-all duration-300">
                <Checkbox
                  id="normal"
                  checked={selectedDiseases.includes("Normal")}
                  onCheckedChange={() => handleDiseaseToggle("Normal")}
                />
                <Label htmlFor="normal" className="font-semibold text-emerald-700 flex items-center space-x-2">
                  <CheckCircle className="h-4 w-4" />
                  <span>Normal (No abnormalities)</span>
                </Label>
              </div>

              {/* Enhanced Disease options */}
              {DISEASE_OPTIONS.map((disease) => (
                <div
                  key={disease}
                  className="flex items-center space-x-3 p-4 border-2 rounded-xl hover:bg-blue-50 hover:border-blue-300 transition-all duration-300"
                >
                  <Checkbox
                    id={disease}
                    checked={selectedDiseases.includes(disease)}
                    onCheckedChange={() => handleDiseaseToggle(disease)}
                  />
                  <Label htmlFor={disease} className="text-sm font-medium text-gray-700">
                    {disease}
                  </Label>
                </div>
              ))}
            </div>
          </div>

          {/* Enhanced Comments Section */}
          <div>
            <Label htmlFor="comments" className="text-lg font-bold text-gray-900 mb-4 block">
              Additional Clinical Notes (Optional)
            </Label>
            <Textarea
              id="comments"
              placeholder="Any additional clinical observations, context, or notes about this case..."
              value={comments}
              onChange={(e) => setComments(e.target.value)}
              className="mt-2 min-h-[120px] border-2 rounded-xl focus:border-blue-400 transition-colors"
              rows={4}
            />
          </div>

          {/* Enhanced Action Buttons */}
          <div className="flex justify-end space-x-4 pt-6 border-t border-gray-200">
            <Button
              variant="outline"
              onClick={onClose}
              className="px-8 py-3 border-2 hover:bg-gray-50 transition-all duration-300 bg-transparent"
            >
              Cancel
            </Button>
            <Button
              onClick={handleSubmit}
              disabled={isSubmitting}
              className="px-8 py-3 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 shadow-lg hover:shadow-xl transition-all duration-300 transform hover:scale-[1.02]"
            >
              {isSubmitting ? (
                <>
                  <Send className="h-4 w-4 mr-2 animate-pulse" />
                  Submitting...
                </>
              ) : (
                <>
                  <Send className="h-4 w-4 mr-2" />
                  Submit Expert Feedback
                </>
              )}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}
