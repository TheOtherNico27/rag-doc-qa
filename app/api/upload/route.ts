// app/api/upload/route.ts
import { NextResponse } from "next/server";
import { extractText, getDocumentProxy } from "unpdf";
import { chunkDocument } from "@/lib/chunking";
import { embedTexts } from "@/lib/embeddings";
import { addChunks, clear, size } from "@/lib/vectorStore";

export async function POST(request: Request) {
  try {
    const formData = await request.formData();
    const file = formData.get("file");

    if (!file || !(file instanceof File)) {
      return NextResponse.json(
        { error: "No file received. Make sure you selected a PDF." },
        { status: 400 }
      );
    }
    if (file.type !== "application/pdf") {
      return NextResponse.json(
        { error: `Expected a PDF, but got "${file.type}". Upload a .pdf file.` },
        { status: 400 }
      );
    }

    const arrayBuffer = await file.arrayBuffer();
    const bytes = new Uint8Array(arrayBuffer);
    const pdf = await getDocumentProxy(bytes);
    const { totalPages, text } = await extractText(pdf, { mergePages: false });
    const pages = Array.isArray(text) ? text : [text];

    const chunks = chunkDocument(pages);
    const chunkTexts = chunks.map((c) => c.text);
    const vectors = await embedTexts(chunkTexts);

    // NEW: clear any previously-ingested document, then store this one.
    // (v1 handles one document at a time — clearing prevents old chunks
    //  from contaminating answers about the new document.)
    clear();
    addChunks(chunks, vectors);

    return NextResponse.json({
      fileName: file.name,
      totalPages,
      chunkCount: chunks.length,
      storedChunks: size(), // confirms chunks are now IN the store
    });
  } catch (err) {
    return NextResponse.json(
      { error: `Failed to process PDF: ${err instanceof Error ? err.message : String(err)}` },
      { status: 500 }
    );
  }
}