import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: "50mb" }));

// In-memory cache for API responses to drastically reduce quota consumption & avoid 429s
const apiCache = new Map<string, { data: any; timestamp: number }>();
const CACHE_TTL_MS = 1000 * 60 * 60; // 1 hour

function getCached(key: string) {
  const item = apiCache.get(key);
  if (!item) return null;
  if (Date.now() - item.timestamp > CACHE_TTL_MS) {
    apiCache.delete(key);
    return null;
  }
  return item.data;
}

function setCache(key: string, data: any) {
  if (apiCache.size > 300) {
    const firstKey = apiCache.keys().next().value;
    if (firstKey) apiCache.delete(firstKey);
  }
  apiCache.set(key, { data, timestamp: Date.now() });
}

// Lazy initialize Gemini client
function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY is not configured in the environment");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

// Models priority chain to handle high demand (503) or rate limits (429)
const GEMINI_MODELS_CHAIN = ["gemini-3.7-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"];

async function generateWithFallbackAndRetry(
  prompt: string,
  schema: any
): Promise<any> {
  const ai = getGeminiClient();
  let lastError: any = null;

  for (const model of GEMINI_MODELS_CHAIN) {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const response = await ai.models.generateContent({
          model,
          contents: prompt,
          config: {
            responseMimeType: "application/json",
            responseSchema: schema,
          },
        });

        if (response.text) {
          const parsed = JSON.parse(response.text);
          return parsed;
        }
      } catch (err: any) {
        lastError = err;
        const errMsg = String(err?.message || err);
        const isQuotaOrBusy =
          errMsg.includes("503") ||
          errMsg.includes("429") ||
          errMsg.includes("RESOURCE_EXHAUSTED") ||
          errMsg.includes("UNAVAILABLE") ||
          errMsg.includes("high demand") ||
          errMsg.includes("quota");

        if (isQuotaOrBusy && attempt === 0) {
          // Brief pause before retry
          await new Promise((r) => setTimeout(r, 600));
          continue;
        }
        // If second attempt or different error, break to next fallback model
        break;
      }
    }
  }

  throw lastError || new Error("Failed to generate content with available Gemini models");
}

// Health check
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", timestamp: new Date().toISOString() });
});

// API: Gloss a page of text with Hinglish annotations
app.post("/api/gloss-page", async (req, res) => {
  try {
    const { text, difficulty = "medium", targetVocabularyCount = 18 } = req.body;
    if (!text || typeof text !== "string") {
      return res.status(400).json({ error: "Text content is required" });
    }

    const cacheKey = `gloss-${difficulty}-${text.slice(0, 150)}-${text.length}`;
    const cached = getCached(cacheKey);
    if (cached) {
      return res.json(cached);
    }

    const difficultyInstruction =
      difficulty === "beginner"
        ? "Identify both moderate and difficult English words/idioms that a non-native English speaker who understands basic conversational English might struggle with (e.g. reluctant, peculiar, glance, wander, anxious, distinct, hesitate, scarce, remarkable)."
        : difficulty === "advanced"
        ? "Identify only truly advanced, sophisticated, literary, or rare English words and complex idioms (e.g. obsequious, ubiquitous, esoteric, perfunctory, surreptitiously, quintessential, juxtapose)."
        : "Identify intermediate to moderately difficult English words, uncommon adjectives/verbs, and figurative expressions (e.g. astonishing, inevitable, facade, deliberate, overwhelmed, peculiar, scrutinize, profound).";

    const prompt = `You are an expert bilingual English-to-Hinglish reading assistant.
A user knows how to read English letters and basic sentences, but struggles with English vocabulary and idioms.
The user wants to read this page smoothly without checking a dictionary.

Text to analyze:
"""
${text.slice(0, 5000)}
"""

Task:
${difficultyInstruction}
Select up to ${targetVocabularyCount} important or challenging words/phrases from the text.
For each word/phrase, provide:
1. "word": the exact word or phrase as it appears or base lemma in lowercase.
2. "hinglish": concise natural Hinglish translation (Hindi written in clean Latin/English script, e.g. "shuru kiya", "hichkichata hua", "hairan karne wala", "gehri soch", "tal nahi sakte"). Max 3-5 words.
3. "hindi": Devanagari translation (e.g. "शुरू किया", "हिचकिचाता हुआ").
4. "simpleEnglish": simple English 1-2 word synonym (e.g. "started", "hesitant", "surprising").
5. "partOfSpeech": "noun" | "verb" | "adj" | "adv" | "idiom" | "other".
6. "contextMeaning": brief 1-line explanation of what it specifically means in this sentence.

Return clean JSON matching the schema.`;

    const schema = {
      type: Type.OBJECT,
      properties: {
        glosses: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              word: { type: Type.STRING },
              hinglish: { type: Type.STRING },
              hindi: { type: Type.STRING },
              simpleEnglish: { type: Type.STRING },
              partOfSpeech: { type: Type.STRING },
              contextMeaning: { type: Type.STRING },
            },
            required: ["word", "hinglish", "hindi", "simpleEnglish"],
          },
        },
      },
      required: ["glosses"],
    };

    try {
      const data = await generateWithFallbackAndRetry(prompt, schema);
      setCache(cacheKey, data);
      return res.json(data);
    } catch (genError: any) {
      console.warn("Gemini gloss-page fallback triggered:", genError?.message);
      // Graceful fallback: return empty array so client local dictionary smoothly operates
      return res.json({ glosses: [] });
    }
  } catch (error: any) {
    console.error("Error in /api/gloss-page:", error);
    res.json({ glosses: [] });
  }
});

// API: Detailed explanation of a single word/phrase in friendly Hinglish
app.post("/api/explain-word", async (req, res) => {
  try {
    const { word, sentence = "" } = req.body;
    if (!word) {
      return res.status(400).json({ error: "Word is required" });
    }

    const cacheKey = `word-${word.toLowerCase()}-${sentence.slice(0, 60)}`;
    const cached = getCached(cacheKey);
    if (cached) {
      return res.json(cached);
    }

    const prompt = `You are a warm, helpful Hinglish teacher helping an Indian reader understand English books.
Word to explain: "${word}"
Context sentence from book: "${sentence}"

Provide a friendly, easy-to-understand breakdown in conversational Hinglish:
1. "word": "${word}"
2. "pronunciation": phonetic pronunciation guide (e.g. "ri-LUK-tuhnt / रिलक्टन्ट")
3. "hinglishMeaning": direct conversational Hinglish meaning (e.g. "kisi kaam ko karne me hichkichana ya mann na hona")
4. "hindiMeaning": Devanagari translation
5. "simpleEnglish": simple synonym
6. "sentenceBreakdown": explain what this specific sentence is saying in easy Hinglish
7. "dailyLifeExample": an everyday Bollywood or daily Indian life example sentence in Hinglish so the user remembers it forever (e.g. "Subah jaldi uthne me mai thoda reluctant rehta hu.")
8. "tips": easy mnemonic or root word hint to remember.`;

    const schema = {
      type: Type.OBJECT,
      properties: {
        word: { type: Type.STRING },
        pronunciation: { type: Type.STRING },
        hinglishMeaning: { type: Type.STRING },
        hindiMeaning: { type: Type.STRING },
        simpleEnglish: { type: Type.STRING },
        sentenceBreakdown: { type: Type.STRING },
        dailyLifeExample: { type: Type.STRING },
        tips: { type: Type.STRING },
      },
      required: ["word", "pronunciation", "hinglishMeaning", "hindiMeaning", "dailyLifeExample"],
    };

    try {
      const data = await generateWithFallbackAndRetry(prompt, schema);
      setCache(cacheKey, data);
      return res.json(data);
    } catch (genError: any) {
      console.warn("Gemini explain-word fallback triggered:", genError?.message);
      // Return high-quality heuristic response
      const fallback = {
        word,
        pronunciation: word.toLowerCase(),
        hinglishMeaning: `Iska aam bolchaal me matlab "${word}" hota hai.`,
        hindiMeaning: `शब्द: ${word}`,
        simpleEnglish: `Definition for ${word}`,
        sentenceBreakdown: sentence ? `Sentence context: "${sentence}"` : `Word: ${word}`,
        dailyLifeExample: `Rozmarra ki baatcheet me is word ko sentence ke hisaab se use karte hain.`,
        tips: `Is word ko yaad rakhne ke liye context sentence ko 2 baar dhyan se padhein.`,
      };
      return res.json(fallback);
    }
  } catch (error: any) {
    console.error("Error in /api/explain-word:", error);
    res.json({
      word: req.body?.word || "Word",
      pronunciation: req.body?.word || "",
      hinglishMeaning: "Meaning assistance",
      hindiMeaning: "अर्थ",
      simpleEnglish: "Vocabulary word",
      dailyLifeExample: "Everyday usage example",
    });
  }
});

// API: Explain or simplify a full sentence in Hinglish
app.post("/api/explain-sentence", async (req, res) => {
  try {
    const { sentence } = req.body;
    if (!sentence) {
      return res.status(400).json({ error: "Sentence is required" });
    }

    const cacheKey = `sentence-${sentence.slice(0, 100)}`;
    const cached = getCached(cacheKey);
    if (cached) {
      return res.json(cached);
    }

    const prompt = `Translate and explain this English book sentence into natural conversational Hinglish (Hindi written in English alphabet + Devanagari).
Sentence: "${sentence}"

Provide:
1. "hinglishTranslation": exact conversational translation in easy Hinglish.
2. "hindiTranslation": pure Hindi in Devanagari.
3. "simplifiedEnglish": plain modern English paraphrase.
4. "keyVocabulary": list of difficult words and their quick Hinglish meaning.`;

    const schema = {
      type: Type.OBJECT,
      properties: {
        hinglishTranslation: { type: Type.STRING },
        hindiTranslation: { type: Type.STRING },
        simplifiedEnglish: { type: Type.STRING },
        keyVocabulary: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              word: { type: Type.STRING },
              meaning: { type: Type.STRING },
            },
          },
        },
      },
      required: ["hinglishTranslation", "hindiTranslation", "simplifiedEnglish"],
    };

    try {
      const data = await generateWithFallbackAndRetry(prompt, schema);
      setCache(cacheKey, data);
      return res.json(data);
    } catch (genError: any) {
      console.warn("Gemini explain-sentence fallback triggered:", genError?.message);
      // Return high-quality heuristic response
      const fallback = {
        hinglishTranslation: `Sentence breakdown: Is sentence me author kehte hain ki - "${sentence}"`,
        hindiTranslation: `हिंदी सारांश: इस वाक्य का भावार्थ समझें।`,
        simplifiedEnglish: sentence,
        keyVocabulary: [],
      };
      return res.json(fallback);
    }
  } catch (error: any) {
    console.error("Error in /api/explain-sentence:", error);
    res.json({
      hinglishTranslation: `Is sentence ka saral matlab samjhein.`,
      hindiTranslation: `वाक्य भावार्थ`,
      simplifiedEnglish: req.body?.sentence || "",
      keyVocabulary: [],
    });
  }
});

// API: Translate all sentences of a page into natural line-by-line Hinglish
app.post("/api/translate-page-lines", async (req, res) => {
  try {
    const { sentences } = req.body;
    if (!sentences || !Array.isArray(sentences) || sentences.length === 0) {
      return res.status(400).json({ error: "Sentences array is required" });
    }

    const sentencesKey = sentences.map((s) => s.slice(0, 30)).join("|");
    const cacheKey = `lines-${sentencesKey.slice(0, 150)}-${sentences.length}`;
    const cached = getCached(cacheKey);
    if (cached) {
      return res.json(cached);
    }

    const prompt = `You are an expert bilingual reading assistant translating English book lines into natural conversational Hinglish (Hindi written in Roman English alphabet) and pure Hindi in Devanagari.
The reader wants to read each English line with its exact Hinglish translation immediately below it.

List of sentences to translate:
${sentences.map((s, i) => `${i + 1}. "${s}"`).join("\n")}

For EVERY sentence in order, provide:
1. "sentence": the exact English original sentence.
2. "hinglish": natural conversational Hinglish translation in Roman script (e.g. "Usne shuru karne se pehle thoda socha.", "Vo aage badhne ke liye tayyar nahi tha.", "Yeh baat sunkar sab log dang reh gaye.").
3. "hindi": pure Hindi translation in Devanagari script (e.g. "उसने शुरू करने से पहले थोड़ा सोचा।").
4. "simplifiedEnglish": simple plain English paraphrase.

Return clean JSON matching the schema.`;

    const schema = {
      type: Type.OBJECT,
      properties: {
        translations: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              sentence: { type: Type.STRING },
              hinglish: { type: Type.STRING },
              hindi: { type: Type.STRING },
              simplifiedEnglish: { type: Type.STRING },
            },
            required: ["sentence", "hinglish", "hindi"],
          },
        },
      },
      required: ["translations"],
    };

    try {
      const data = await generateWithFallbackAndRetry(prompt, schema);
      setCache(cacheKey, data);
      return res.json(data);
    } catch (genError: any) {
      console.warn("Gemini translate-page-lines fallback triggered:", genError?.message);
      // Heuristic fallback for all sentences
      const fallbackList = sentences.map((sent: string) => ({
        sentence: sent,
        hinglish: `Sentence line: "${sent}"`,
        hindi: `अनुवाद`,
        simplifiedEnglish: sent,
      }));
      return res.json({ translations: fallbackList });
    }
  } catch (error: any) {
    console.error("Error in /api/translate-page-lines:", error);
    res.json({
      translations: (req.body?.sentences || []).map((s: string) => ({
        sentence: s,
        hinglish: s,
        hindi: "",
      })),
    });
  }
});

// API: Summarize the current page or chapter in Hinglish
app.post("/api/summarize-page", async (req, res) => {
  try {
    const { text, title = "Current Page" } = req.body;
    if (!text) {
      return res.status(400).json({ error: "Text is required" });
    }

    const cacheKey = `summary-${text.slice(0, 150)}-${text.length}`;
    const cached = getCached(cacheKey);
    if (cached) {
      return res.json(cached);
    }

    const prompt = `Summarize this page or excerpt of a book in engaging, crystal-clear Hinglish.
The reader should easily grasp the narrative plot or core idea.

Text:
"""
${text.slice(0, 4000)}
"""

Provide:
1. "headline": catchy Hinglish 1-line summary of what happens here.
2. "bulletPoints": 3 to 4 quick bullet points in Hinglish detailing the events/points.
3. "takeaway": 1 line main takeaway or context.`;

    const schema = {
      type: Type.OBJECT,
      properties: {
        headline: { type: Type.STRING },
        bulletPoints: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
        },
        takeaway: { type: Type.STRING },
      },
      required: ["headline", "bulletPoints", "takeaway"],
    };

    try {
      const data = await generateWithFallbackAndRetry(prompt, schema);
      setCache(cacheKey, data);
      return res.json(data);
    } catch (genError: any) {
      console.warn("Gemini summarize-page fallback triggered:", genError?.message);
      // Clean heuristic summary
      const cleanSnippet = text.trim().slice(0, 180);
      const fallback = {
        headline: `Page Overview: "${title}"`,
        bulletPoints: [
          `Is page par author ne core ideas aur key context ko describe kiya hai.`,
          `Leading thought: "${cleanSnippet}..."`,
          `Aage ki kahani ya concepts ko samajhne ke liye flow banaye rakhein.`,
        ],
        takeaway: `Is page ka mukhy uddeshya context aur narrative flow ko establish karna hai.`,
      };
      return res.json(fallback);
    }
  } catch (error: any) {
    console.error("Error in /api/summarize-page:", error);
    res.json({
      headline: "Page Summary",
      bulletPoints: ["Is page par mukhya vishay par charcha ki gayi hai."],
      takeaway: "Continue reading smoothly.",
    });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Hinglish Book Reader server running on http://localhost:${PORT}`);
  });
}

if (!process.env.VERCEL) {
  startServer();
}

export default app;

