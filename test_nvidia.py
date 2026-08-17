import urllib.request
import json
import sys
import os

url = "https://integrate.api.nvidia.com/v1/chat/completions"

def generate_code(prompt):
    print(f"\nSending prompt to NVIDIA API (llama-3.1-8b-instruct)...")
    
    payload = {
      "model": "meta/llama-3.1-8b-instruct",
      "messages": [
        {
          "role": "system",
          "content": "You are an expert web developer. The user will ask you to build a website/component. Return ONLY the code, with no markdown code block formatting (like ```html), and no chat conversation. Just the raw code."
        },
        {
          "role": "user",
          "content": prompt
        }
      ],
      "max_tokens": 4000
    }
    
    headers = {
      "Authorization": "Bearer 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",
      "Content-Type": "application/json"
    }

    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers)

    try:
        with urllib.request.urlopen(req) as response:
            result = response.read().decode('utf-8')
            json_response = json.loads(result)
            content = json_response['choices'][0]['message']['content']
            return content
    except urllib.error.URLError as e:
        print(f"API Connection Error: {e.reason}")
        if hasattr(e, 'read'):
            print(e.read().decode('utf-8'))
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

if __name__ == "__main__":
    print("========================================")
    print("  NVIDIA Site Generator Fallback Tool   ")
    print("========================================")
    
    output_filename = input("\nEnter the filename to save the code to (e.g., index.html): ").strip()
    if not output_filename:
        print("Filename is required. Exiting...")
        sys.exit(1)
        
    print("\nEnter your instructions/prompt. Type 'END' on a new line when you are finished:")
    prompt_lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        prompt_lines.append(line)
        
    user_prompt = "\n".join(prompt_lines).strip()
    
    if not user_prompt:
        print("Prompt is required. Exiting...")
        sys.exit(1)
    
    generated_content = generate_code(user_prompt)
    
    if generated_content:
        # Strip markdown formatting just in case the LLM disobeys the system prompt
        if generated_content.startswith("```"):
            lines = generated_content.split('\n')
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].strip() == "```":
                lines = lines[:-1]
            generated_content = '\n'.join(lines)
            
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write(generated_content.strip())
        print(f"\n[SUCCESS] Successfully generated code and saved to -> {output_filename}")
