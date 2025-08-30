from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import google.generativeai as genai
import requests
import os
from dotenv import load_dotenv
import asyncio
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import uuid

# Load environment variables
load_dotenv()

app = FastAPI()

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel('gemini-1.5-flash')

# Memory System Classes
class ConversationMemory:
    def __init__(self):
        self.sessions: Dict[str, Dict] = {}
        self.user_preferences: Dict[str, Dict] = {}
        self.conversation_summaries: Dict[str, List[str]] = {}
        
    def create_session(self, session_id: str):
        """Create a new conversation session"""
        self.sessions[session_id] = {
            'created_at': datetime.now(),
            'last_active': datetime.now(),
            'messages': [],
            'context': {},
            'user_info': {},
            'topics_discussed': set(),
            'search_history': []
        }
        
    def add_message(self, session_id: str, message: str, response: str, is_web_search: bool = False):
        """Add message to session memory"""
        if session_id not in self.sessions:
            self.create_session(session_id)
            
        session = self.sessions[session_id]
        session['last_active'] = datetime.now()
        session['messages'].append({
            'timestamp': datetime.now(),
            'user_message': message,
            'bot_response': response,
            'is_web_search': is_web_search
        })
        
        # Extract topics and user info
        self._extract_context(session_id, message, response)
        
        # Keep only last 20 messages to manage memory
        if len(session['messages']) > 20:
            session['messages'] = session['messages'][-20:]
    
    def _extract_context(self, session_id: str, message: str, response: str):
        """Extract context and user preferences from conversation"""
        session = self.sessions[session_id]
        message_lower = message.lower()
        
        # Extract user preferences
        if 'my name is' in message_lower or 'i am' in message_lower:
            words = message_lower.split()
            if 'my name is' in message_lower:
                idx = words.index('is') + 1
                if idx < len(words):
                    session['user_info']['name'] = words[idx].title()
            elif 'i am' in message_lower and len(words) > 2:
                session['user_info']['name'] = words[2].title()
        
        # Extract interests and preferences
        interests_keywords = ['love', 'like', 'enjoy', 'favorite', 'prefer', 'interested in']
        for keyword in interests_keywords:
            if keyword in message_lower:
                if 'interests' not in session['user_info']:
                    session['user_info']['interests'] = []
                # Simple extraction - this could be enhanced with NLP
                session['user_info']['interests'].append(message.split(keyword)[1].split('.')[0].strip())
        
        # Track topics
        topics = ['weather', 'programming', 'sports', 'music', 'movies', 'food', 'travel', 'technology']
        for topic in topics:
            if topic in message_lower:
                session['topics_discussed'].add(topic)
    
    def get_context(self, session_id: str) -> str:
        """Get conversation context for the AI"""
        if session_id not in self.sessions:
            return ""
            
        session = self.sessions[session_id]
        context_parts = []
        
        # User information
        if session['user_info']:
            user_info = []
            if 'name' in session['user_info']:
                user_info.append(f"User's name: {session['user_info']['name']}")
            if 'interests' in session['user_info']:
                user_info.append(f"User's interests: {', '.join(session['user_info']['interests'][-3:])}")  # Last 3 interests
            if user_info:
                context_parts.append("User Information: " + "; ".join(user_info))
        
        # Recent conversation context
        recent_messages = session['messages'][-5:]  # Last 5 messages
        if recent_messages:
            context_parts.append("Recent conversation context:")
            for msg in recent_messages:
                context_parts.append(f"User: {msg['user_message'][:100]}...")
                context_parts.append(f"You: {msg['bot_response'][:100]}...")
        
        # Topics discussed
        if session['topics_discussed']:
            context_parts.append(f"Topics discussed: {', '.join(list(session['topics_discussed'])[-5:])}")
        
        return "\n".join(context_parts)
    
    def cleanup_old_sessions(self):
        """Remove sessions older than 24 hours"""
        cutoff = datetime.now() - timedelta(hours=24)
        to_remove = [
            session_id for session_id, session in self.sessions.items()
            if session['last_active'] < cutoff
        ]
        for session_id in to_remove:
            del self.sessions[session_id]

# Initialize memory system
memory_system = ConversationMemory()

class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    is_web_search: bool = False
    session_id: str
    memory_used: bool = False

def search_web(query):
    """Enhanced web search with multiple sources"""
    results = []
    
    # Check if it's a weather query
    if any(word in query.lower() for word in ['weather', 'temperature', 'forecast', 'climate']):
        weather_result = get_weather_info(query)
        if weather_result:
            results.append(weather_result)
    
    # Try DuckDuckGo Instant Answer API
    try:
        url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1&skip_disambig=1"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        # Extract relevant information
        if data.get("Abstract"):
            results.append(f"Summary: {data['Abstract']}")
        if data.get("Definition"):
            results.append(f"Definition: {data['Definition']}")
        if data.get("Answer"):
            results.append(f"Answer: {data['Answer']}")
        
        # Try to get some related topics
        if data.get("RelatedTopics"):
            for topic in data["RelatedTopics"][:2]:  # First 2 topics
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(f"• {topic['Text']}")
    except Exception as e:
        results.append(f"DuckDuckGo search error: {str(e)}")
    
    # Try Wikipedia search for general queries
    try:
        wiki_result = search_wikipedia(query)
        if wiki_result:
            results.append(wiki_result)
    except Exception as e:
        pass
    
    return "\n".join(results) if results else "No specific real-time information found, but I can provide general knowledge about this topic."

def get_weather_info(query):
    """Get weather information using OpenWeatherMap-like free services"""
    try:
        # Extract city from query
        city = "bangalore"  # default
        query_lower = query.lower()
        
        # Try to extract city name from query
        words = query_lower.replace('weather', '').replace('temperature', '').replace('forecast', '').strip().split()
        if words:
            city = words[-1]  # assume last word is city name
        
        # Use wttr.in service (free weather API)
        url = f"https://wttr.in/{city}?format=j1"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            current = data.get('current_condition', [{}])[0]
            
            temp_c = current.get('temp_C', 'N/A')
            temp_f = current.get('temp_F', 'N/A')
            feels_like = current.get('FeelsLikeC', 'N/A')
            humidity = current.get('humidity', 'N/A')
            weather_desc = current.get('weatherDesc', [{}])[0].get('value', 'N/A')
            
            weather_info = f"""Current Weather in {city.title()}:
• Temperature: {temp_c}°C ({temp_f}°F)
• Feels like: {feels_like}°C
• Condition: {weather_desc}
• Humidity: {humidity}%
• Last updated: Real-time data from wttr.in"""
            
            return weather_info
        else:
            # Fallback weather info
            return f"Weather service temporarily unavailable. For current weather in {city.title()}, please check weather.com or your local weather app."
            
    except Exception as e:
        return None

def search_wikipedia(query):
    """Search Wikipedia for general information"""
    try:
        # Wikipedia API search
        search_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query.replace(' ', '_')}"
        response = requests.get(search_url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('extract'):
                return f"Wikipedia: {data['extract'][:300]}..."
        
        # Try search API if direct lookup fails
        search_url = f"https://en.wikipedia.org/w/api.php?action=query&format=json&list=search&srsearch={query}&srlimit=1"
        response = requests.get(search_url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            results = data.get('query', {}).get('search', [])
            if results:
                title = results[0].get('title', '')
                snippet = results[0].get('snippet', '').replace('<span class="searchmatch">', '').replace('</span>', '')
                return f"Wikipedia ({title}): {snippet}..."
                
    except Exception as e:
        pass
    return None

def needs_web_search(message):
    """Determine if a message needs web search"""
    web_keywords = [
        "current", "latest", "recent", "today", "news", "weather", 
        "stock price", "what's happening", "trending", "update",
        "search", "find", "look up", "google"
    ]
    return any(keyword in message.lower() for keyword in web_keywords)

@app.get("/", response_class=HTMLResponse)
async def read_root():
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Chatbot with Memory & Web Search</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .chat-container {
            width: 90%;
            max-width: 800px;
            height: 85vh;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }
        
        .chat-header {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 20px;
            text-align: center;
            position: relative;
        }
        
        .chat-title {
            font-size: 24px;
            font-weight: bold;
            margin-bottom: 5px;
        }
        
        .chat-subtitle {
            font-size: 14px;
            opacity: 0.9;
        }
        
        .memory-indicator {
            position: absolute;
            top: 15px;
            right: 20px;
            background: rgba(255,255,255,0.2);
            padding: 5px 10px;
            border-radius: 15px;
            font-size: 12px;
            display: flex;
            align-items: center;
        }
        
        .memory-dot {
            width: 8px;
            height: 8px;
            background: #4CAF50;
            border-radius: 50%;
            margin-right: 5px;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            background: #f8f9fa;
        }
        
        .message {
            margin-bottom: 15px;
            display: flex;
            animation: slideIn 0.3s ease-out;
        }
        
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message.user {
            justify-content: flex-end;
        }
        
        .message-content {
            max-width: 70%;
            padding: 12px 18px;
            border-radius: 18px;
            word-wrap: break-word;
            position: relative;
        }
        
        .message.user .message-content {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .message.bot .message-content {
            background: white;
            color: #333;
            border: 1px solid #e1e5e9;
        }
        
        .badge-container {
            display: flex;
            gap: 5px;
            margin-bottom: 8px;
        }
        
        .web-search-badge {
            display: inline-block;
            background: #28a745;
            color: white;
            font-size: 10px;
            padding: 2px 6px;
            border-radius: 10px;
        }
        
        .memory-badge {
            display: inline-block;
            background: #6f42c1;
            color: white;
            font-size: 10px;
            padding: 2px 6px;
            border-radius: 10px;
        }
        
        .input-container {
            display: flex;
            padding: 20px;
            background: white;
            border-top: 1px solid #e1e5e9;
        }
        
        .message-input {
            flex: 1;
            padding: 15px;
            border: 2px solid #e1e5e9;
            border-radius: 25px;
            font-size: 16px;
            outline: none;
            transition: border-color 0.3s;
        }
        
        .message-input:focus {
            border-color: #667eea;
        }
        
        .send-button {
            margin-left: 10px;
            padding: 15px 25px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: transform 0.2s;
        }
        
        .send-button:hover {
            transform: scale(1.05);
        }
        
        .send-button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .loading {
            display: flex;
            align-items: center;
            margin-bottom: 15px;
        }
        
        .loading .message-content {
            background: #f0f8ff;
            border: 2px solid #4facfe;
            display: flex;
            align-items: center;
            min-height: 50px;
        }
        
        .spinner {
            width: 20px;
            height: 20px;
            border: 3px solid #e3f2fd;
            border-top: 3px solid #4facfe;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-right: 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .search-animation {
            color: #4facfe;
            font-weight: bold;
        }
        
        .typing-dots {
            display: inline-flex;
            align-items: center;
        }
        
        .typing-dots span {
            height: 8px;
            width: 8px;
            background-color: #4facfe;
            border-radius: 50%;
            display: inline-block;
            margin: 0 2px;
            animation: typing 1.4s infinite ease-in-out;
        }
        
        .typing-dots span:nth-child(1) { animation-delay: 0s; }
        .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
        .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 80%, 100% { transform: scale(1); opacity: 0.5; }
            40% { transform: scale(1.2); opacity: 1; }
        }
        
        .memory-stats {
            position: absolute;
            top: 15px;
            left: 20px;
            background: rgba(255,255,255,0.2);
            padding: 5px 10px;
            border-radius: 15px;
            font-size: 12px;
        }
        
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #c1c1c1;
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: #a8a8a8;
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="chat-header">
            <div class="memory-stats" id="memoryStats">Session: New</div>
            <div class="chat-title">🧠 Smart AI Chatbot</div>
            <div class="chat-subtitle">With Memory System & Web Search</div>
            <div class="memory-indicator">
                <div class="memory-dot"></div>
                Memory Active
            </div>
        </div>
        <div class="chat-messages" id="chatMessages">
            <div class="message bot">
                <div class="message-content">
                    <div class="badge-container">
                        <div class="memory-badge">🧠 Memory</div>
                    </div>
                    Hello! I'm your smart AI assistant with memory and web search capabilities. 
                    I can remember our conversation, your preferences, and search the web when needed. 
                    Try telling me your name or interests! 🌟
                </div>
            </div>
        </div>
        <div class="input-container">
            <input type="text" class="message-input" id="messageInput" 
                   placeholder="Type your message here... (I'll remember our conversation!)" maxlength="500">
            <button class="send-button" id="sendButton" onclick="sendMessage()">Send</button>
        </div>
    </div>

    <script>
        const chatMessages = document.getElementById('chatMessages');
        const messageInput = document.getElementById('messageInput');
        const sendButton = document.getElementById('sendButton');
        const memoryStats = document.getElementById('memoryStats');
        
        let sessionId = generateSessionId();
        let messageCount = 0;

        function generateSessionId() {
            return 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
        }

        messageInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        function updateMemoryStats() {
            memoryStats.textContent = `Messages: ${messageCount}`;
        }

        function addMessage(content, isUser, isWebSearch = false, memoryUsed = false) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user' : 'bot'}`;
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            
            if (!isUser && (isWebSearch || memoryUsed)) {
                const badgeContainer = document.createElement('div');
                badgeContainer.className = 'badge-container';
                
                if (isWebSearch) {
                    const webBadge = document.createElement('div');
                    webBadge.className = 'web-search-badge';
                    webBadge.textContent = '🌐 Web Search';
                    badgeContainer.appendChild(webBadge);
                }
                
                if (memoryUsed) {
                    const memoryBadge = document.createElement('div');
                    memoryBadge.className = 'memory-badge';
                    memoryBadge.textContent = '🧠 Memory';
                    badgeContainer.appendChild(memoryBadge);
                }
                
                contentDiv.appendChild(badgeContainer);
            }
            
            const textNode = document.createElement('div');
            textNode.textContent = content;
            contentDiv.appendChild(textNode);
            
            messageDiv.appendChild(contentDiv);
            chatMessages.appendChild(messageDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
            
            if (!isUser) {
                messageCount++;
                updateMemoryStats();
            }
        }

        function addLoadingMessage(isWebSearch = false, memoryActive = false) {
            const messageDiv = document.createElement('div');
            messageDiv.className = 'loading';
            messageDiv.id = 'loadingMessage';
            
            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            
            const spinner = document.createElement('div');
            spinner.className = 'spinner';
            
            const textDiv = document.createElement('div');
            let loadingText = 'Thinking...';
            if (isWebSearch && memoryActive) {
                loadingText = '🧠 Checking memory & 🌐 Searching web...';
            } else if (isWebSearch) {
                loadingText = '🌐 Searching the web...';
            } else if (memoryActive) {
                loadingText = '🧠 Recalling our conversation...';
            }
            
            textDiv.innerHTML = `
                <div class="search-animation">${loadingText}</div>
                <div class="typing-dots">
                    <span></span><span></span><span></span>
                </div>
            `;
            
            contentDiv.appendChild(spinner);
            contentDiv.appendChild(textDiv);
            messageDiv.appendChild(contentDiv);
            chatMessages.appendChild(messageDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function removeLoadingMessage() {
            const loadingMessage = document.getElementById('loadingMessage');
            if (loadingMessage) {
                loadingMessage.remove();
            }
        }

        async function sendMessage() {
            const message = messageInput.value.trim();
            if (!message) return;

            // Disable input and button
            messageInput.disabled = true;
            sendButton.disabled = true;
            
            // Add user message
            addMessage(message, true);
            messageInput.value = '';

            // Determine if this might need web search
            const webKeywords = ['current', 'latest', 'recent', 'today', 'news', 'weather', 'search', 'find', 'look up'];
            const needsWebSearch = webKeywords.some(keyword => message.toLowerCase().includes(keyword));
            
            // Memory is always active
            const memoryActive = true;
            
            // Add loading message
            addLoadingMessage(needsWebSearch, memoryActive);

            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ 
                        message: message,
                        session_id: sessionId
                    })
                });

                const data = await response.json();
                
                removeLoadingMessage();
                
                if (response.ok) {
                    // Update session ID if new one was created
                    sessionId = data.session_id;
                    addMessage(data.response, false, data.is_web_search, data.memory_used);
                } else {
                    addMessage('Sorry, I encountered an error: ' + data.detail, false);
                }
            } catch (error) {
                removeLoadingMessage();
                addMessage('Sorry, I encountered a connection error. Please try again.', false);
            }

            // Re-enable input and button
            messageInput.disabled = false;
            sendButton.disabled = false;
            messageInput.focus();
        }

        // Focus on input when page loads
        window.onload = function() {
            messageInput.focus();
            updateMemoryStats();
        }
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)

@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    try:
        # Check if Gemini API key is configured
        if not os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") == "your_gemini_api_key_here":
            raise HTTPException(status_code=500, detail="Please configure your Gemini API key in the .env file")
        
        # Clean up old sessions periodically
        memory_system.cleanup_old_sessions()
        
        user_message = message.message.strip()
        session_id = message.session_id or str(uuid.uuid4())
        
        # Get conversation context from memory
        context = memory_system.get_context(session_id)
        memory_used = bool(context)
        
        is_web_search = needs_web_search(user_message)
        
        if is_web_search:
            # Add delay to show search animation
            await asyncio.sleep(2)
            
            # Search the web first
            search_results = search_web(user_message)
            
            # Create enhanced prompt with both memory context and search results
            prompt = f"""
            {context}
            
            User question: {user_message}
            
            Web search results: {search_results}
            
            Please provide a helpful and personalized response based on:
            1. The conversation context and user information above (if available)
            2. The web search results
            
            Make the response conversational and reference previous context when relevant.
            If you know the user's name or interests, incorporate them naturally into your response.
            """
        else:
            # Add small delay for normal processing
            await asyncio.sleep(1)
            
            # Create prompt with memory context
            if context:
                prompt = f"""
                {context}
                
                User message: {user_message}
                
                Please provide a helpful and personalized response based on our conversation history.
                Reference previous context, the user's name, interests, or topics we've discussed when relevant.
                Be conversational and show that you remember our interaction.
                """
            else:
                prompt = user_message
        
        # Generate response using Gemini
        try:
            response = model.generate_content(prompt)
            if not response.text:
                raise Exception("Empty response from Gemini")
            
            bot_response = response.text
            
        except Exception as gemini_error:
            # Fallback response if Gemini fails
            if "API_KEY" in str(gemini_error).upper():
                raise HTTPException(status_code=500, detail="Invalid Gemini API key. Please check your .env file")
            elif "QUOTA" in str(gemini_error).upper():
                raise HTTPException(status_code=500, detail="Gemini API quota exceeded. Please try again later")
            else:
                # Try alternative model names
                try:
                    alt_model = genai.GenerativeModel('gemini-1.5-pro')
                    response = alt_model.generate_content(prompt)
                    bot_response = response.text
                except:
                    try:
                        alt_model = genai.GenerativeModel('gemini-pro')
                        response = alt_model.generate_content(prompt)
                        bot_response = response.text
                    except:
                        raise HTTPException(status_code=500, detail=f"Gemini API error: {str(gemini_error)}")
        
        # Store conversation in memory
        memory_system.add_message(session_id, user_message, bot_response, is_web_search)
        
        return ChatResponse(
            response=bot_response,
            is_web_search=is_web_search,
            session_id=session_id,
            memory_used=memory_used
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")

# New endpoint to get memory stats (optional)
@app.get("/memory/{session_id}")
async def get_memory_stats(session_id: str):
    """Get memory statistics for a session"""
    if session_id not in memory_system.sessions:
        return {"error": "Session not found"}
    
    session = memory_system.sessions[session_id]
    return {
        "session_id": session_id,
        "created_at": session['created_at'].isoformat(),
        "last_active": session['last_active'].isoformat(),
        "total_messages": len(session['messages']),
        "user_info": session['user_info'],
        "topics_discussed": list(session['topics_discussed']),
        "search_count": sum(1 for msg in session['messages'] if msg['is_web_search'])
    }

# Endpoint to clear memory for a session
@app.delete("/memory/{session_id}")
async def clear_memory(session_id: str):
    """Clear memory for a specific session"""
    if session_id in memory_system.sessions:
        del memory_system.sessions[session_id]
        return {"message": f"Memory cleared for session {session_id}"}
    return {"error": "Session not found"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)