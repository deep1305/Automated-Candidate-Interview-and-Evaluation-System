const chatWindow = document.getElementById("chatWindow");
const statusEl = document.getElementById("connectionStatus");
const startBtn = document.getElementById("startBtn");
const endBtn = document.getElementById("endBtn");
const sendBtn = document.getElementById("sendBtn");
const candidateForm = document.getElementById("candidateForm");
const candidateInput = document.getElementById("candidateInput");
const jobPositionInput = document.getElementById("jobPosition");

let socket = null;
let waitingForCandidateTurn = false;

function clearChat() {
    chatWindow.innerHTML = '<p class="empty-state">Start an interview to begin.</p>';
}

function scrollToBottom() {
    chatWindow.scrollTop = chatWindow.scrollHeight;
}

function setStatus(online) {
    statusEl.textContent = online ? "Connected" : "Disconnected";
    statusEl.classList.toggle("online", online);
    statusEl.classList.toggle("offline", !online);
}

function setInputEnabled(enabled) {
    waitingForCandidateTurn = enabled;
    candidateInput.disabled = !enabled;
    sendBtn.disabled = !enabled;
    candidateInput.placeholder = enabled
        ? "Your turn: type your answer..."
        : "Wait for your turn...";

    if (enabled) {
        candidateInput.focus();
    }
}

function setSessionControls(active) {
    startBtn.disabled = active;
    endBtn.disabled = !active;
    jobPositionInput.disabled = active;
}

function getRoleClass(role) {
    const normalized = role.toLowerCase();
    if (normalized.includes("interviewer")) return "interviewer";
    if (normalized.includes("candidate")) return "candidate";
    if (normalized.includes("evaluator")) return "evaluator";
    return "system";
}

function appendMessage(role, text) {
    const empty = chatWindow.querySelector(".empty-state");
    if (empty) empty.remove();

    const roleClass = getRoleClass(role);
    const msg = document.createElement("article");
    msg.className = `msg ${roleClass}`;

    const roleLine = document.createElement("span");
    roleLine.className = "role";
    roleLine.textContent = roleClass === "system" ? "Assistant" : role;

    const content = document.createElement("div");
    content.textContent = text;

    msg.appendChild(roleLine);
    msg.appendChild(content);
    chatWindow.appendChild(msg);
    scrollToBottom();
}

function parseAndRenderServerText(rawText) {
    if (rawText === "SYSTEM_TURN:USER") {
        setInputEnabled(true);
        appendMessage("System", "Your turn: answer the interview question.");
        return;
    }

    const splitAt = rawText.indexOf(":");
    if (splitAt === -1) {
        appendMessage("System", rawText);
        return;
    }

    const role = rawText.slice(0, splitAt).trim();
    const content = rawText.slice(splitAt + 1).trim();
    const normalizedRole = role.toLowerCase();

    // Candidate answers are already rendered on submit; skip server echo to avoid duplicates.
    if (normalizedRole.includes("candidate")) {
        return;
    }

    // Ignore empty payload events to avoid rendering "Candidate (empty)" bubbles.
    if (!content) {
        return;
    }
    appendMessage(role || "System", content);
}

function openSocket() {
    if (socket && socket.readyState === WebSocket.OPEN) return;

    const jobPosition = encodeURIComponent(jobPositionInput.value.trim() || "AI Engineer");
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/interview?job_position=${jobPosition}`;

    socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        setStatus(true);
        setSessionControls(true);
        setInputEnabled(false);
        appendMessage("System", `Interview started for role: ${decodeURIComponent(jobPosition)}`);
    };

    socket.onmessage = (event) => {
        parseAndRenderServerText(String(event.data));
    };

    socket.onerror = () => {
        appendMessage("System", "Connection error. Please restart the interview.");
    };

    socket.onclose = () => {
        setStatus(false);
        setSessionControls(false);
        setInputEnabled(false);
        appendMessage("System", "Session ended.");
    };
}

function closeSocket() {
    if (!socket) return;
    socket.close();
    socket = null;
}

startBtn.addEventListener("click", () => {
    clearChat();
    openSocket();
});

endBtn.addEventListener("click", () => {
    closeSocket();
});

candidateForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!waitingForCandidateTurn || !socket || socket.readyState !== WebSocket.OPEN) return;

    const answer = candidateInput.value.trim();
    if (!answer) return;

    socket.send(answer);
    appendMessage("Candidate", answer);
    candidateInput.value = "";
    setInputEnabled(false);
});

candidateInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        candidateForm.requestSubmit();
    }
});

clearChat();
setStatus(false);
setSessionControls(false);
setInputEnabled(false);
