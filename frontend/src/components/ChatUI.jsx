import { useState, useRef, useEffect } from 'react'
import axios from 'axios'

const API_BASE = import.meta.env.VITE_API_URL || ''

// Loading spinner component
function LoadingSpinner() {
  return (
    <div className="flex gap-1 py-2">
      <span className="w-2 h-2 bg-accent-primary rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
      <span className="w-2 h-2 bg-accent-primary rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
      <span className="w-2 h-2 bg-accent-primary rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
    </div>
  )
}

// Single message bubble
function MessageBubble({ message, isUser, timestamp, metadata }) {
  const time = timestamp ? new Date(timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''
  return (
    <div className={`flex justify-${isUser ? 'end' : 'start'} animate-fade-in`}>
      <div
        className={`max-w-[85%] md:max-w-[70%] rounded-2xl px-4 py-3 shadow-lg ${
          isUser
            ? 'bg-accent-primary/20 text-accent-secondary border border-accent-primary/30'
            : 'bg-dark-700 text-gray-100 border border-dark-600'
        }`}
      >
        <p className="text-sm md:text-base whitespace-pre-wrap break-words">{message}</p>
        <div className="flex items-center justify-between mt-2 gap-3">
          <span className="text-xs text-dark-500">{time}</span>
          {metadata && !isUser && (
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="px-2 py-0.5 rounded-full bg-dark-600 text-gray-400">
                {metadata.sentiment}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-dark-600 text-gray-400">
                {metadata.intent}
              </span>
              <span className="px-2 py-0.5 rounded-full bg-dark-600 text-gray-400">
                {metadata.response_time_ms}ms
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default function ChatUI() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const sendMessage = async (e) => {
    e?.preventDefault()
    const text = input.trim()
    if (!text || loading) return

    setInput('')
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: text, timestamp: new Date().toISOString() },
    ])
    setLoading(true)
    setError(null)

    try {
      const { data } = await axios.post(`${API_BASE}/chat`, { message: text })
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.response,
          timestamp: new Date().toISOString(),
          metadata: {
            sentiment: data.sentiment,
            intent: data.intent,
            response_time_ms: data.response_time_ms,
          },
        },
      ])
    } catch (err) {
      const msg = err.response?.data?.detail || err.message || 'Failed to get response'
      setError(msg)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Error: ${msg}`,
          timestamp: new Date().toISOString(),
          isError: true,
        },
      ])
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }

  const clearChat = async () => {
    try {
      await axios.delete(`${API_BASE}/chat`)
    } catch (_) {}
    setMessages([])
    setError(null)
    inputRef.current?.focus()
  }

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto">
      {/* Header */}
      <header className="flex items-center justify-between px-4 py-3 border-b border-dark-600 bg-dark-800/80 backdrop-blur">
        <h1 className="text-lg font-semibold text-white">AI/ML Chatbot</h1>
        <button
          onClick={clearChat}
          className="px-3 py-1.5 text-sm rounded-lg bg-dark-600 hover:bg-dark-500 text-gray-300 hover:text-white transition-colors"
        >
          Clear Chat
        </button>
      </header>

      {/* Messages area */}
      <div className="flex-1 overflow-y-auto scrollbar-thin px-4 py-6 space-y-4">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-center text-dark-500 animate-fade-in">
            <p className="text-lg mb-2">Start a conversation</p>
            <p className="text-sm">Powered by Flan-T5 • Sentiment & Intent detection</p>
          </div>
        )}
        {messages.map((msg, i) => (
          <MessageBubble
            key={i}
            message={msg.content}
            isUser={msg.role === 'user'}
            timestamp={msg.timestamp}
            metadata={msg.metadata}
          />
        ))}
        {loading && (
          <div className="flex justify-start animate-fade-in">
            <div className="bg-dark-700 border border-dark-600 rounded-2xl px-4 py-3">
              <LoadingSpinner />
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Error banner */}
      {error && (
        <div className="mx-4 mb-2 px-4 py-2 rounded-lg bg-error/10 border border-error/30 text-error text-sm">
          {error}
        </div>
      )}

      {/* Input area */}
      <form onSubmit={sendMessage} className="p-4 border-t border-dark-600 bg-dark-800/80">
        <div className="flex gap-2">
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Type your message..."
            className="flex-1 px-4 py-3 rounded-xl bg-dark-700 border border-dark-600 text-white placeholder-dark-500 focus:outline-none focus:ring-2 focus:ring-accent-primary/50 focus:border-accent-primary transition-all"
            disabled={loading}
            maxLength={2000}
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="px-5 py-3 rounded-xl bg-accent-primary hover:bg-accent-secondary text-dark-900 font-medium disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            Send
          </button>
        </div>
      </form>
    </div>
  )
}
