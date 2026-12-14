export function LoadingSpinner() {
  return (
    <div className="min-h-screen relative overflow-hidden flex items-center justify-center hologram-container">
      {/* Static Background */}
      <div className="fixed inset-0 -z-10">
        {/* Base solid background */}
        <div className="absolute inset-0 bg-slate-900"></div>

        {/* Static holographic grid */}
        <div className="absolute inset-0 hologram-grid"></div>
      </div>

      <div className="text-center relative">
        <div className="relative mb-8">
          {/* Static loading rings */}
          <div className="rounded-full h-24 w-24 border-4 border-cyan-400/30 border-t-cyan-400 mx-auto"></div>
          <div className="absolute inset-2 rounded-full h-20 w-20 border-2 border-transparent border-b-blue-400"></div>
        </div>

        <div className="space-y-3">
          <p className="text-3xl font-bold hologram-text-primary">INITIALIZING INTERFACE</p>
          <p className="hologram-text-secondary text-xl">Neural network diagnostic system loading...</p>
        </div>

        <div className="mt-8 flex justify-center space-x-2">
          <div className="w-3 h-3 bg-gradient-to-r from-cyan-400 to-blue-400 rounded-full hologram-glow-cyan"></div>
          <div className="w-3 h-3 bg-gradient-to-r from-purple-400 to-pink-400 rounded-full hologram-glow-purple"></div>
          <div className="w-3 h-3 bg-gradient-to-r from-blue-400 to-cyan-400 rounded-full hologram-glow-blue"></div>
        </div>

        {/* Status indicators */}
        <div className="hologram-standby-indicators">
          <div className="hologram-indicator active"></div>
          <div className="hologram-indicator active"></div>
          <div className="hologram-indicator active"></div>
        </div>
      </div>
    </div>
  )
}
