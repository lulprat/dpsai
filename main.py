import os
                print(
                    "EMBEDDING ERROR:",
                    repr(error),
                )


                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Could not create "
                        "Hugging Face embeddings: "
                        + str(error)
                    ),
                )




            index.append({
                "file":
                    filename,


                "page":
                    page_number,


                "class_name":
                    str(class_name),


                "subject":
                    subject,


                "text":
                    chunk,


                "embedding":
                    vector,
            })




            chunks_added += 1




    save_index(index)




    return {
        "success": True,
        "filename": filename,
        "pages": len(pdf.pages),
        "chunks": chunks_added,
        "class_name": class_name,
        "subject": subject,
    }




# =========================================================
# HEALTH CHECK
# =========================================================


@app.get("/api/health")
def health():


    return {
        "status": "ok",
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBED_MODEL,
        "image_model": IMAGE_MODEL,
    }




# =========================================================
# START LOCAL SERVER
# =========================================================


if __name__ == "__main__":


    import uvicorn


    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
