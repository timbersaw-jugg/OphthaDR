import { useEffect, useState } from 'react'
// import { useState } from 'react'
import './App.css'

// const API_URL = 'http://127.0.0.1:8000'
const API_URL = '/api'
const CLASS_NAMES = [
  'No DR',
  'Mild',
  'Moderate',
  'Severe',
  'Proliferative DR',
]

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Release the previous preview URL when it changes or the component unmounts.
  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview)
      }
    }
  }, [preview])

  function handleFileChange(event) {
    const selected = event.target.files?.[0]
    if (!selected) return

    // 1. Validate file format first
    if (!['image/jpeg', 'image/png'].includes(selected.type)) {
      setError('Invalid file format. Please upload a JPG or PNG image.')
      return
    }

    // 2. Validate file size second
    if (selected.size > 3 * 1024 * 1024) {
      setError('Image size must not exceed 3 MB.')
      return
    }

    // if (preview) URL.revokeObjectURL(preview)

    setFile(selected)
    setPreview(URL.createObjectURL(selected))
    setResult(null)
    setError('')
  }

  async function handleAnalyze() {
    if (!file) return

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(`${API_URL}/infer`, {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail?.[0]?.msg || 'Inference failed.')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Could not connect to the inference API.')
    } finally {
      setLoading(false)
    }
  }

  function clearImage() {
    // if (preview) URL.revokeObjectURL(preview)
    setFile(null)
    setPreview(null)
    setResult(null)
    setError('')
  }

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <span className="brand-icon">O</span>
          <span>OphthaDR</span>
        </div>
        <span className="status">Research Prototype</span>
      </header>

      <main className="dashboard">
        <section className="intro">
          <p className="eyebrow">AI-ASSISTED RETINAL ANALYSIS</p>
          <h1>Diabetic Retinopathy Screening</h1>
          <p>Analyze retinal fundus images using deep learning and visual explanations.</p>
        </section>

        <section className="workspace">
          <div className="panel">
            <h2>Upload retinal image</h2>
            <p>Select a fundus image for analysis.</p>

            <label className="upload-area" htmlFor="fundus-upload">
              {preview ? (
                <img className="image-preview" src={preview} alt="Retinal fundus" />
              ) : (
                <>
                  <span className="upload-icon">↑</span>
                  <strong>Choose an image</strong>
                  <span>JPG or PNG</span>
                </>
              )}
            </label>

            <input
              id="fundus-upload"
              className="file-input"
              type="file"
              accept="image/jpeg,image/png"
              onChange={handleFileChange}
            />

            {file && (
              <div className="file-info">
                <strong>{file.name}</strong>
                <span>{(file.size / 1024).toFixed(1)} KB</span>
                <button className="remove-button" onClick={clearImage}>
                  Remove image
                </button>
              </div>
            )}

            <button
              className="analyze-button"
              disabled={!file || loading}
              onClick={handleAnalyze}
            >
              {loading ? 'Analyzing...' : 'Analyze image'}
            </button>

            {error && <p className="error-message">{error}</p>}
          </div>

          <div className="panel results-panel">
            <h2>Analysis results</h2>

            {!result && !loading && (
              <div className="empty-state">
                <div className="empty-icon">◎</div>
                <strong>Awaiting analysis</strong>
                <p>Upload a retinal image and select Analyze image.</p>
              </div>
            )}

            {loading && (
              <div className="empty-state">
                <strong>Processing retinal image...</strong>
                <p>Classification and Grad-CAM generation are in progress.</p>
              </div>
            )}

            {result && (
              <div className="result-content">
                <div className="prediction">
                  <span>Predicted DR stage</span>
                  <h3>{CLASS_NAMES[result.prediction] ?? 'Unknown'}</h3>
                  <strong>
                    {(Math.max(...result.confidence) * 100).toFixed(2)}% confidence
                  </strong>
                </div>

                <h3>Class probabilities</h3>

                {CLASS_NAMES.map((name, index) => (
                  <div className="probability" key={name}>
                    <div className="probability-label">
                      <span>{name}</span>
                      <span>{(result.confidence[index] * 100).toFixed(2)}%</span>
                    </div>
                    <div className="probability-track">
                      <div
                        className="probability-fill"
                        style={{ width: `${result.confidence[index] * 100}%` }}
                      />
                    </div>
                  </div>
                ))}

                {result.overlay_thumb_b64 && (
                  <div className="gradcam-result">
                    <h3>Grad-CAM explanation</h3>
                    <img
                      src={`data:image/png;base64,${result.overlay_thumb_b64}`}
                      alt="Grad-CAM visualization"
                    />
                  </div>
                )}

                {result.qa_flags?.length > 0 && (
                  <p className="error-message">
                    Quality flags: {result.qa_flags.join(', ')}
                  </p>
                )}
              </div>
            )}
          </div>
        </section>

        <footer>
          Research-use prototype. Not intended for clinical diagnosis.
        </footer>
      </main>
    </div>
  )
}

export default App
