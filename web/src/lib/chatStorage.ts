export interface SerializedMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  metadata?: {
    strategyUsed?: string;
    confidence?: number;
    latency?: number;
    chunksProcessed?: number;
    strategyExplanation?: string;
  };
}

export interface SavedChat {
  id: string;
  title: string;
  documentName: string;
  uploadedFilename: string;
  messages: SerializedMessage[];
  createdAt: string;
  updatedAt: string;
}

const STORAGE_KEY = 'rag_research_chats';

function readAllChats(): SavedChat[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeAllChats(chats: SavedChat[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  } catch {
    // ignore quota / serialization errors
  }
}

export function loadChatsFromStorage(): SavedChat[] {
  return readAllChats().sort(
    (a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime()
  );
}

export function saveChatToStorage(chat: SavedChat): void {
  const chats = readAllChats();
  const existingIndex = chats.findIndex(c => c.id === chat.id);
  const updatedChat: SavedChat = { ...chat, updatedAt: new Date().toISOString() };

  if (existingIndex >= 0) {
    chats[existingIndex] = updatedChat;
  } else {
    chats.push(updatedChat);
  }
  writeAllChats(chats);
}

export function deleteChatFromStorage(chatId: string): void {
  const chats = readAllChats().filter(c => c.id !== chatId);
  writeAllChats(chats);
}

export function getChatFromStorage(chatId: string): SavedChat | undefined {
  return readAllChats().find(c => c.id === chatId);
}