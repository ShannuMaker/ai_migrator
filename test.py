import os
import re
from dataclasses import dataclass
from typing import List, Tuple

from google import genai

PRIMARY_MODEL = "models/gemini-2.5-flash"
FALLBACK_MODEL = "models/gemini-2.5-flash"

# Use environment variable, not hardcoded secrets
# Windows PowerShell:
#   setx GOOGLE_API_KEY "your_key_here"
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is not set")

client = genai.Client(api_key=API_KEY)


@dataclass
class Issue:
    rule: str
    detail: str


def dedupe_refcursor_params(sql: str) -> Tuple[str, List[Issue]]:
    """
    Deduplicate repeated REFCURSOR parameters in the procedure signature.
    Keeps the first occurrence and removes later duplicates.
    """
    issues: List[Issue] = []

    m = re.search(
        r'(?is)(CREATE\s+OR\s+REPLACE\s+PROCEDURE\s+.*?\()(?P<params>.*?)(\)\s*AS\s*\$\$)',
        sql
    )
    if not m:
        return sql, issues

    prefix = m.group(1)
    params = m.group("params")
    suffix = m.group(3)

    parts = [p.strip() for p in params.split(",")]
    seen_refcursors = set()
    cleaned_parts = []

    for part in parts:
        ref_m = re.search(
            r'(?i)^(IN\s+OUT|INOUT|OUT)?\s*([A-Za-z_][A-Za-z0-9_]*)\s+REFCURSOR\s*$',
            part
        )
        if ref_m:
            cursor_name = ref_m.group(2).lower()
            if cursor_name in seen_refcursors:
                issues.append(Issue("duplicate_refcursor", f"Removed duplicate cursor parameter: {cursor_name}"))
                continue
            seen_refcursors.add(cursor_name)

        cleaned_parts.append(part)

    new_sql = prefix + ", ".join(cleaned_parts) + suffix + sql[m.end(3):]
    return new_sql, issues


def preprocess_sqlines(sql: str) -> Tuple[str, List[Issue]]:
    """
    Deterministic cleanup before calling the LLM.
    """
    issues: List[Issue] = []
    out = sql

    # Remove SQL_SAFE_UPDATES assignments
    out2 = re.sub(r'(?im)^\s*SQL_SAFE_UPDATES\s*:=\s*0\s*;\s*$', '', out)
    if out2 != out:
        issues.append(Issue("mysql_only_statement", "Removed SQL_SAFE_UPDATES assignment"))
        out = out2

    # Replace NOW(3) with precision-aware PostgreSQL timestamp
    out2 = re.sub(r'(?i)\bNOW\s*\(\s*3\s*\)', 'NOW()', out)
    if out2 != out:
        issues.append(Issue("timestamp_precision", "Replaced NOW(3) with CURRENT_TIMESTAMP(3)"))
        out = out2

    # Replace bare NOW() only if you want a deterministic timestamp form
    # You can comment this out if you prefer to preserve NOW()
    out2 = re.sub(r'(?i)\bNOW\s*\(\s*\)', 'CURRENT_TIMESTAMP', out)
    if out2 != out:
        issues.append(Issue("timestamp_function", "Replaced NOW() with CURRENT_TIMESTAMP"))
        out = out2

    # Remove START TRANSACTION inside procedure bodies
    # PostgreSQL procedures can COMMIT/ROLLBACK, but do not need START TRANSACTION in procedure flow.
    out2 = re.sub(r'(?im)^\s*START\s+TRANSACTION\s*;\s*$', '', out)
    if out2 != out:
        issues.append(Issue("transaction_statement", "Removed START TRANSACTION from procedure body"))
        out = out2

    # Deduplicate repeated REFCURSOR params
    out, ref_issues = dedupe_refcursor_params(out)
    issues.extend(ref_issues)

    return out, issues


def build_prompt(sql: str) -> str:
    return f"""
You are a PostgreSQL migration assistant.

Task:
Fix ONLY syntax and compatibility issues in this SQLines-converted procedure.

Hard rules:
1. Do NOT rename or create variables, parameters, cursors, tables, or columns.
2. Do NOT introduce new variables like _decl, _new, _tmp, etc.
3. Preserve business logic and identifier names exactly.
4. Remove cursor usage:
- Do NOT use REFCURSOR in output.
- Convert all cursor-based outputs into JSON-based output.
5. Preserve transaction semantics. In PostgreSQL procedures, COMMIT and ROLLBACK are allowed; do not insert START TRANSACTION inside the procedure body.
6. Return ONLY executable PostgreSQL code. Do not add explanations or inline commentary.
7. Do not output NOW(3). Use NOW() .
8. Remove or fix MySQL-only syntax only when required for PostgreSQL compatibility.
9. BEGIN-END Keyword Rule:
- Do NOT remove BEGIN or END keywords from the input.
- Can Change logic in it but according to above mentioned rules only.
10. JSON Output Rule:
- Do NOT use jsonb_set for building output JSON.
- Build JSON directly using row_to_json(...) for single-row outputs.
- Build JSON arrays using json_agg(row_to_json(...)) for multi-row outputs.
- Assign the final JSON object directly to output_json.
- Preserve all table names, column names, variable names, and business logic.

11.Format output procedure for better understanding.

Common fixes allowed:
- IFNULL -> COALESCE
- LIMIT offset,count -> LIMIT count OFFSET offset
- SQL_SAFE_UPDATES removal
- MySQL-specific syntax cleanup
- refcursor cleanup
- exception block cleanup if needed

Input:
{sql}
""".strip()


def choose_model(sql: str) -> str:
    """
    Primary model for normal conversions; fallback to PRO for hard cases.
    """
    upper = sql.upper()
    if len(sql) > 300 or "JSON_TABLE" in upper or "PREPARE" in upper or "CURSOR" in upper:
        return PRIMARY_MODEL
    return PRIMARY_MODEL


def call_gemini(model: str, prompt: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text


def validate_output(sql: str) -> List[str]:
    """
    Lightweight validator to catch common bad outputs before you trust them.
    """
    problems = []

    #if re.search(r'(?i)\bNOW\s*\(\s*\d+\s*\)', sql):
    #    problems.append("Found NOW(n); use CURRENT_TIMESTAMP(n) instead.")

    if "_decl" in sql.lower() or "_tmp" in sql.lower() or "_new" in sql.lower():
        problems.append("Found new variable-like suffix (_decl/_tmp/_new).")

    if re.search(r'(?im)^\s*START\s+TRANSACTION\s*;\s*$', sql):
        problems.append("Found START TRANSACTION inside procedure body.")

    if "SQL_SAFE_UPDATES" in sql.upper():
        problems.append("Found SQL_SAFE_UPDATES, which is MySQL-specific.")

    return problems


def process_procedure(sql: str) -> str:
    cleaned_sql, issues = preprocess_sqlines(sql)

    print("Preprocess issues:")
    for issue in issues:
        print(f"- {issue.rule}: {issue.detail}")

    prompt = build_prompt(cleaned_sql)
    model = choose_model(cleaned_sql)

    print(f"\nUsing model: {model}")
    output = call_gemini(model, prompt)

    problems = validate_output(output)
    if problems:
        print("\nValidation failed on primary model output:")
        for p in problems:
            print(f"- {p}")

        fallback_prompt = f"""
You are a PostgreSQL migration assistant.

Task:
Fix ONLY syntax and compatibility issues in this SQLines-converted procedure.

Hard rules:
1. Do NOT rename or create variables, parameters, cursors, tables, or columns.
2. Do NOT introduce new variables like _decl, _new, _tmp, etc.
3. Preserve business logic and identifier names exactly.
4. Remove cursor usage:
- Do NOT use REFCURSOR in output.
- Convert all cursor-based outputs into JSON-based output.
5. Preserve transaction semantics. In PostgreSQL procedures, COMMIT and ROLLBACK are allowed; do not insert START TRANSACTION inside the procedure body.
6. Return ONLY executable PostgreSQL code. Do not add explanations or inline commentary.
7. Do not output NOW(3). Use NOW() .
8. Remove or fix MySQL-only syntax only when required for PostgreSQL compatibility.
9. BEGIN-END Keyword Rule:
- Do NOT remove BEGIN or END keywords from the input.
- Can Change logic in it but according to above mentioned rules only.
10. JSON Output Rule:
- Do NOT use jsonb_set for building output JSON.
- Do NOT use json_build_object for building ouptut JSON.
- Build JSON directly using row_to_json(...) for single-row outputs.
- Build JSON arrays using json_agg(row_to_json(...)) for multi-row outputs.
- DO NOT use := for Assign final JSON object directly to output_json
- Assign the final JSON object directly to output_json USING INTO ONLY.
- Preserve all table names, column names, variable names, and business logic.

11.Format output procedure for better understanding.

Common fixes allowed:
- IFNULL -> COALESCE
- LIMIT offset,count -> LIMIT count OFFSET offset
- SQL_SAFE_UPDATES removal
- MySQL-specific syntax cleanup
- refcursor cleanup
- exception block cleanup if needed

Input:
{output}
""".strip()

        print(f"\nRetrying with fallback model: {FALLBACK_MODEL}")
        output = call_gemini(FALLBACK_MODEL, fallback_prompt)

    return output


if __name__ == "__main__":
    sqlines_procedure = """
CREATE OR REPLACE  PROCEDURE Get_Asset_LookUpType(
P_TypeName		VARCHAR(10),
P_ValueDescr	VARCHAR(50), IN OUT cur REFCURSOR, IN OUT cur2 REFCURSOR, IN OUT cur3 REFCURSOR, IN OUT cur4 REFCURSOR, IN OUT cur5 REFCURSOR, IN OUT cur6 REFCURSOR, IN OUT cur7 REFCURSOR, IN OUT cur8 REFCURSOR, IN OUT cur9 REFCURSOR, IN OUT cur10 REFCURSOR, IN OUT cur11 REFCURSOR, IN OUT cur12 REFCURSOR, IN OUT cur13 REFCURSOR, IN OUT cur14 REFCURSOR
)
AS $$

	DECLARE	V_TypeValue	INT;
v_handler_invoked TEXT;

BEGIN
	
	EXCEPTION

            WHEN NO_DATA_FOUND THEN
                p2 := 'No data found';
                Open cur for
                SELECT sts, msg FROM StatusMessage WHERE sm_id = 11;

            WHEN OTHERS THEN
                GET STACKED DIAGNOSTICS p2 = MESSAGE_TEXT;
                INSERT INTO ErrorMsg (StoredProcedureName, Error_Msg)
                VALUES ('Get_Asset_LookUpType', p2);

                Open cur for
                SELECT sts, msg, p2 AS ErrMsg
                FROM StatusMessage
                WHERE sm_id = 11;
	
	IF EXISTS(SELECT 'X' FROM LookupType WHERE  TypeName = P_TypeName LIMIT 1) THEN
    BEGIN
		IF (P_TypeName = 'ATYPE') THEN
        BEGIN
			OPEN cur FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			SELECT TypeValue INTO V_TypeValue FROM LookupType 
            WHERE TypeName = P_TypeName AND ValueDescr = P_ValueDescr;
			
			OPEN cur2 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
			FROM LookupType WHERE TypeName = 'ATYPE' AND ParentID = V_TypeValue;
		END;
        ELSE IF (P_TypeName = 'ASTPR') THEN
        BEGIN
			OPEN cur3 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			OPEN cur4 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
			FROM LookupType WHERE TypeName = 'ASTPR';        
        END;
        ELSE IF (P_TypeName = 'ABXST') THEN
        BEGIN
			OPEN cur5 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			OPEN cur6 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
			FROM LookupType WHERE TypeName = 'ABXST';        
        END;
        ELSE IF (P_TypeName = 'AIOTD' AND P_ValueDescr = 'BIKE') THEN
        BEGIN
			OPEN cur7 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			OPEN cur8 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
            FROM LookupType
			WHERE TypeName = 'AIOTD' AND RowStatus = 'A' AND ParentID IN 
            (SELECT TypeValue FROM LookupType WHERE TypeName = 'ATYPE' AND RowStatus = 'A' AND ValueDescr = P_ValueDescr)
            ORDER BY TypeValue;
        END;
		ELSE IF (P_TypeName = 'AIOTD' AND P_ValueDescr <> 'BIKE') THEN
        BEGIN
			OPEN cur9 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			OPEN cur10 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
            FROM LookupType
			WHERE TypeName = 'AIOTD' AND RowStatus = 'A' AND ParentID IS NULL
            ORDER BY TypeValue;
        END;
        ELSE IF (P_TypeName = 'ASTCD') THEN
        BEGIN
			OPEN cur11 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 16;
			
			SELECT TypeValue INTO V_TypeValue FROM LookupType 
            WHERE TypeName = P_TypeName AND ValueDescr = P_ValueDescr;
			
			OPEN cur12 FOR SELECT TypeValue AS id, TypeName AS typename, NameDescr AS name, ValueDescr AS value 
			FROM LookupType WHERE TypeName = 'ASTSB' AND ParentID = V_TypeValue;
		END;
        ELSE
        BEGIN
			OPEN cur13 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 36;
        END;
        END IF;
        END IF;
        END IF;
        END IF;
        END IF;
        END IF;
	END;
    ELSE
    BEGIN
		OPEN cur14 FOR SELECT sts, msg FROM StatusMessage WHERE sm_id = 33;
    END;
    END IF;
    


END;
$$ LANGUAGE plpgsql;
"""

    result = process_procedure(sqlines_procedure)
    print("\n=== Final Output ===\n")
    print(result)
