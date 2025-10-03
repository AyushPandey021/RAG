import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";
import { createRequire } from "module";
const require = createRequire(import.meta.url);
const pdfParse = require("pdf-parse");

import { ChromaClient } from "chromadb";
import { pipeline } from "@xenova/transformers";

const app = express();
const upload = multer({ dest: "uploads/" });

app.use(express.json());

// ----------------------
// Initialize ChromaDB
// ----------------------
const chroma = new ChromaClient({
  host: "127.0.0.1",
  port: 8000,
  ssl: false,
});

let collection;
async function getCollection() {
  if (!collection) {
    const cols = await chroma.listCollections();
    const existing = cols.find((c) => c.name === "all_docs");
    if (existing) {
      collection = await chroma.getCollection("all_docs");
    } else {
      collection = await chroma.createCollection({
        name: "all_docs",
        metadata: { description: "All uploaded documents" },
      });
    }
  }
  return collection;
}

// ----------------------
// Initialize Embedding & LLM
// ----------------------
let embedder, llm;

async function initModels() {
  embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L12-v2");
  llm = await pipeline("text-generation", "Xenova/mistral-7b-instruct-v0.1");
}

await initModels();

// ----------------------
// Upload Route
// ----------------------
app.post("/upload", upload.array("files"), async (req, res) => {
  try {
    const files = req.files;
    if (!files || files.length === 0) {
      return res.status(400).json({ success: false, detail: "No files uploaded" });
    }

    const col = await getCollection();

    for (const file of files) {
      let content = "";

      if (file.originalname.endsWith(".txt")) {
        content = fs.readFileSync(file.path, "utf-8");
      } else if (file.originalname.endsWith(".pdf")) {
        const dataBuffer = fs.readFileSync(file.path);
        const pdfData = await pdfParse(dataBuffer);
        content = pdfData.text;
      } else {
        fs.unlinkSync(file.path);
        return res.status(400).json({ success: false, detail: "Only .txt and .pdf supported" });
      }

      // Split into chunks
      const chunks = content.match(/[\s\S]{1,1000}/g) || [];

      for (let i = 0; i < chunks.length; i++) {
        const embedding = await embedder(chunks[i]);
        await col.add({
          ids: [`${file.originalname}_chunk_${i}`],
          embeddings: [embedding.data[0]],
          documents: [chunks[i]],
          metadatas: [{ source: file.originalname }],
        });
      }

      fs.unlinkSync(file.path);
    }

    res.json({ success: true, message: "Files uploaded and embedded" });
  } catch (err) {
    console.error(err);
    res.status(500).json({ success: false, detail: err.message });
  }
});

// ----------------------
// Ask Route
// ----------------------
app.post("/ask", async (req, res) => {
  try {
    const { question } = req.body;
    if (!question || question.trim() === "") {
      return res.status(400).json({ success: false, detail: "Question is required" });
    }

    const col = await getCollection();

    // Embed question
    const qEmbed = await embedder(question);

    // Query collection
    const results = await col.query({
      queryEmbeddings: [qEmbed.data[0]],
      nResults: 3,
    });

    const context = results.documents.flat().join("\n");

    // Build prompt
    const prompt = `You are a helpful AI assistant. Use the context to answer.

Context:
${context}

Question: ${question}
Answer: `;

    const response = await llm(prompt, { max_new_tokens: 256 });

    res.json({
      answer: response[0].generated_text,
      context,
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ success: false, detail: err.message });
  }
});

// ----------------------
// Collections Route
// ----------------------
app.get("/collections", async (req, res) => {
  try {
    const cols = await chroma.listCollections();
    res.json({ success: true, collections: cols });
  } catch (err) {
    console.error(err);
    res.status(500).json({ success: false, detail: err.message });
  }
});

// ----------------------
// Start Server
// ----------------------
app.listen(8000, () => console.log("🚀 Node backend running on http://localhost:8000"));
