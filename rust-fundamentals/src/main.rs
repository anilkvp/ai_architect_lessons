use std::time::Instant;

#[tokio::main]
async fn main() {
    // initialize structured logging (critical for production)
    tracing_subscriber::fmt::init();

    let result = fetch_embedding("hello world").await;
    println!("Embedding dimension: {}", result.len());

    // --- CONCURRENT EXECUTION ---
    // tokio::join! runs multiple futures concurrently.
    // This is how you parallelize independent operations.
    //  tokio::spawn creates a new async task on the runtime.
    let start = Instant::now();

    // These run CONCURRENTLY, not sequentially
    let (emb1, emb2, emb3) = tokio::join!(
        fetch_embedding("query one"),
        fetch_embedding("query two"),
        fetch_embedding("query three"),
    );

    println!(
        "3 embeddings in {:?} (would be 3x slower sequentially)",
        start.elapsed()
    );

    // --- SPAWNING TASKS ---
    // tokio::spawn creates a new async task on the runtime.
    // Unlike join!, spawned tasks run independently.
    // Use for fire-and-forget operations (logging, caching).

    let handle = tokio::spawn(async move {
        expensive_background_work().await;
        42
    }); // Return value

    let result = handle.await.unwrap();
    println!("Background task returned: {}", result);

    // --- SELECT: RACING FUTURES ---
    // tokio::select! returns as soon as the FIRST future completes.
    // Essential for timeouts and fallback patterns in AI services.

    let answer = tokio::select! {
        result = fetch_from_primary_llm("query") => {
            println!("Primary LLM responded");
            result
        }
        _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => {
            println!("Primary LLM timed out, falling back");
            fetch_from_fallback_llm("query").await
        }
    };

    println!("Answer: {}", answer);
}

async fn fetch_embedding(text: &str) -> Vec<f32> {
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    vec![0.1; 384]
}

async fn expensive_background_work() {
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
}

async fn fetch_from_primary_llm(query: &str) -> String {
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    "Primary response".to_string()
}

async fn fetch_from_fallback_llm(query: &str) -> String {
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    "Fallback response".to_string()
}
