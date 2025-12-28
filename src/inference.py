"""LLM inference and text generation."""


def generate_response(model, tokenizer, prompt, max_new_tokens=256, temperature=0.7):
    """Generate text from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        temperature=temperature, do_sample=True, top_p=0.9,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
