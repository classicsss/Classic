// 使用 marked.js 库来将后端返回的Markdown格式的回答转换为HTML
// 我们将通过CDN在HTML文件中直接引入

document.addEventListener('DOMContentLoaded', () => {
    const messageForm = document.getElementById('message-form');
    const messageInput = document.getElementById('message-input');
    const sendButton = document.getElementById('send-button');
    const chatBox = document.getElementById('chat-box');
    const themeToggle = document.getElementById('theme-toggle');
    const themeIconSun = document.getElementById('theme-icon-sun');
    const themeIconMoon = document.getElementById('theme-icon-moon');

    // New modal elements
    const downloadButton = document.getElementById('download-reports-button');
    const downloadModal = document.getElementById('download-modal');
    const closeModalButton = document.getElementById('close-modal-button');
    const fileListContainer = document.getElementById('file-list');

    const BOT_AVATAR = "https://python.langchain.com/img/favicon.ico";
    const USER_AVATAR = "https://www.gravatar.com/avatar/00000000000000000000000000000000?d=mp&f=y"; // A generic user icon
    
    let chatHistory = [];

    // Theme switcher logic
    const applyTheme = (theme) => {
        if (theme === 'dark') {
            document.body.classList.add('dark-mode');
            themeIconSun.style.display = 'none';
            themeIconMoon.style.display = 'block';
        } else {
            document.body.classList.remove('dark-mode');
            themeIconSun.style.display = 'block';
            themeIconMoon.style.display = 'none';
        }
    };

    const currentTheme = localStorage.getItem('theme') || 'light';
    applyTheme(currentTheme);

    themeToggle.addEventListener('click', () => {
        const newTheme = document.body.classList.contains('dark-mode') ? 'light' : 'dark';
        localStorage.setItem('theme', newTheme);
        applyTheme(newTheme);
    });
    
    // Auto-resize textarea
    messageInput.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = (messageInput.scrollHeight) + 'px';
    });

    // Handle Enter to send, Shift+Enter to newline
    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault(); // Prevent new line
            messageForm.requestSubmit(); // Trigger form submission
        }
    });

    messageForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const userMessage = messageInput.value.trim();
        if (userMessage === '') return;

        chatHistory.push({ role: 'user', content: userMessage });
        addMessageToChat('user', userMessage);
        
        messageInput.value = '';
        messageInput.style.height = 'auto';
        sendButton.disabled = true;

        const botMessageElement = createBotMessageElement();
        chatBox.appendChild(botMessageElement);
        const contentElement = botMessageElement.querySelector('.content');
        contentElement.innerHTML = getLoadingIndicatorHTML();
        scrollToBottom();

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    message: userMessage,
                    history: chatHistory.slice(0, -1) 
                }),
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';

            // 持续读取流
            while (true) {
                const { done, value } = await reader.read();
                if (done) {
                    break;
                }
                
                buffer += decoder.decode(value, { stream: true });
                
                // 按SSE格式处理数据块
                const parts = buffer.split('\n\n');
                buffer = parts.pop(); // 保留不完整的消息片段

                for (const part of parts) {
                    if (part.startsWith('data: ')) {
                        const jsonString = part.substring(6).trim();
                        if (jsonString) {
                            try {
                                const eventData = JSON.parse(jsonString);
                                handleStreamEvent(eventData, contentElement);
                            } catch (e) {
                                console.error('Failed to parse JSON:', jsonString, e);
                                // Display an error in the UI for this message
                                contentElement.innerHTML = `<span class="error-text">请求失败: ${e.message}</span>`;
                                return; // Stop processing this stream
                            }
                        }
                    }
                }
            }

        } catch (error) {
            console.error('Streaming fetch failed:', error);
            contentElement.innerHTML = `<p style="color: red;">请求失败: ${error.message}</p>`;
        } finally {
            sendButton.disabled = false;
        }
    });

    function handleStreamEvent(eventData, contentElement) {
        if (eventData.type === 'plan') {
            const planHtml = '<strong>执行计划:</strong><ul>' + eventData.data.plan.map(step => `<li>${step}</li>`).join('') + '</ul>';
            contentElement.innerHTML = planHtml;
        } else if (eventData.type === 'step') {
            contentElement.innerHTML += `<p>✔️ <b>${eventData.data.step_name.replace(/_/g, ' ')}</b> 已完成...</p>`;
        } else if (eventData.type === 'final_response') {
            const finalHtml = marked.parse(eventData.data.response || "");
            contentElement.innerHTML = finalHtml;
            chatHistory.push({ role: 'bot', content: eventData.data.response });
        } else if (eventData.type === 'error') {
            contentElement.innerHTML = `<p style="color: red;">错误: ${eventData.data.message}</p>`;
        }
        scrollToBottom();
    }

    // Download modal logic
    downloadButton.addEventListener('click', async () => {
        downloadModal.style.display = 'block';
        fileListContainer.innerHTML = '<p>正在加载文件列表...</p>';

        try {
            const response = await fetch('/api/files');
            if (!response.ok) {
                throw new Error('无法从服务器获取文件列表');
            }
            const files = await response.json();
            
            fileListContainer.innerHTML = ''; // Clear loading message
            if (files.length === 0) {
                fileListContainer.innerHTML = '<p>目前没有可供下载的数据。</p>';
            } else {
                files.forEach(filename => {
                    const link = document.createElement('a');
                    link.href = `/download/${filename}`;
                    link.textContent = filename;
                    link.setAttribute('download', filename);
                    fileListContainer.appendChild(link);
                });
            }
        } catch (error) {
            fileListContainer.innerHTML = `<p style="color: red;">加载失败: ${error.message}</p>`;
        }
    });

    closeModalButton.addEventListener('click', () => {
        downloadModal.style.display = 'none';
    });

    window.addEventListener('click', (event) => {
        if (event.target == downloadModal) {
            downloadModal.style.display = 'none';
        }
    });

    function createBotMessageElement() {
        const messageElement = document.createElement('div');
        messageElement.classList.add('message', `bot-message`);

        const avatar = document.createElement('img');
        avatar.src = BOT_AVATAR;
        avatar.alt = 'bot';
        avatar.classList.add('avatar');

        const contentElement = document.createElement('div');
        contentElement.classList.add('content');
        
        messageElement.appendChild(avatar);
        messageElement.appendChild(contentElement);
        return messageElement;
    }

    function getLoadingIndicatorHTML() {
        return `
            <div class="loading-dots-container">
                <div class="loading-dot"></div>
                <div class="loading-dot"></div>
                <div class="loading-dot"></div>
            </div>
        `;
    }

    function addMessageToChat(sender, message) {
        if (sender === 'user') {
            const messageElement = document.createElement('div');
            messageElement.classList.add('message', `${sender}-message`);

            const avatar = document.createElement('img');
            avatar.src = USER_AVATAR;
            avatar.alt = 'user';
            avatar.classList.add('avatar');

            const contentElement = document.createElement('div');
            contentElement.classList.add('content');
            contentElement.textContent = message;
            
            messageElement.appendChild(avatar);
            messageElement.appendChild(contentElement);
            chatBox.appendChild(messageElement);
        }
        // Bot messages are now handled by the streaming logic
        scrollToBottom();
    }

    function scrollToBottom() {
        chatBox.scrollTo({
            top: chatBox.scrollHeight,
            behavior: 'smooth'
        });
    }
}); 