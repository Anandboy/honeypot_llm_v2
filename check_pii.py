import json
import re
import sys
import ipaddress

def is_private_ip(ip_str):
    try:
        ip = ipaddress.ip_address(ip_str)
        return ip.is_private
    except ValueError:
        return False

def redact_text(text):
    # Redact Emails
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    text = re.sub(email_pattern, 'REDACTED_EMAIL@example.com', text)

    # Redact IPv4 (careful not to over-redact versions or simple numbers)
    # We will look for 4 octets.
    ip_pattern = r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
    
    def ip_replacer(match):
        ip_str = match.group(0)
        if not is_private_ip(ip_str):
             # Redact public IPs to a safe random or static one
             return "192.168.1.100" 
        return ip_str

    text = re.sub(ip_pattern, ip_replacer, text)

    # Redact common private keys
    private_key_pattern = r'-----BEGIN [A-Z]+ PRIVATE KEY-----'
    if re.search(private_key_pattern, text):
        text = "REDACTED_PRIVATE_KEY"
    
    # Redact shadow file hashes (simple heuristic for $id$salt$hash)
    # $6$..., $1$..., $2a$...
    shadow_pattern = r'\$[1562ay]\$[a-zA-Z0-9./]+\$[a-zA-Z0-9./]+'
    text = re.sub(shadow_pattern, '$6$REDACTED$HASH', text)

    return text

def main():
    input_file = 'generated_dataset_30k_clean.jsonl'
    output_file = 'generated_dataset_30k_cleaned_final.jsonl'
    
    sensitive_count = 0
    total_lines = 0
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            total_lines += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON at line {total_lines}")
                continue

            original_input = data.get('input', '')
            original_output = data.get('output', '')
            
            cleaned_input = redact_text(original_input)
            cleaned_output = redact_text(original_output)
            
            if cleaned_input != original_input or cleaned_output != original_output:
                sensitive_count += 1
                # print(f"Redacted line {total_lines}")
            
            data['input'] = cleaned_input
            data['output'] = cleaned_output
            
            f_out.write(json.dumps(data) + '\n')
            
    print(f"Processed {total_lines} lines.")
    print(f"Found and redacted potential sensitive info in {sensitive_count} lines.")
    print(f"Cleaned dataset written to {output_file}")

if __name__ == "__main__":
    main()
