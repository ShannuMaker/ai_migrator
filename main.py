import os
import re
from dataclasses import dataclass
from typing import List, Tuple

from google import genai

PRIMARY_MODEL = "models/gemini-1.5-flash"
FALLBACK_MODEL = "models/gemini-1.5-flash"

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
    params = params + """,INOUT sts int DEFAULT 200,INOUT msg text default 'Success',INOUT "ErrMsg" text default null"""
    print(params)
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
4. Use a single cursor unless multiple simultaneously-open cursors are truly required by the original logic.
5. Preserve transaction semantics. In PostgreSQL procedures, COMMIT and ROLLBACK are allowed; do not insert START TRANSACTION inside the procedure body.
6. Return ONLY executable PostgreSQL code. Do not add explanations or inline commentary.
7. Do not output NOW(3). Use NOW() .
8. Remove or fix MySQL-only syntax only when required for PostgreSQL compatibility.
9. BEGIN-END Keyword Rule:
- Do NOT remove BEGIN or END keywords from the input.
- Can Change logic in it but according to above mentioned rules only.
10. REMOVE open cursor for SELECT queries having sts, msg INTO o_sts, o_msg
11. Format output procedure for better understanding.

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
    output = None
    try:
        output = call_gemini(model, prompt)

        problems = validate_output(output)
        if problems:
            print("\nValidation failed on primary model output:")
            for p in problems:
                print(f"- {p}")
    except Exception as e:
        fallback_prompt = f"""
You are a PostgreSQL migration assistant.

Task:
Fix ONLY syntax and compatibility issues in this SQLines-converted procedure.

Hard rules:
1. Do NOT rename or create variables, parameters, cursors, tables, or columns.
2. Do NOT introduce new variables like _decl, _new, _tmp, etc.
3. Preserve business logic and identifier names exactly.
4. Use a single cursor unless multiple simultaneously-open cursors are truly required by the original logic.
5. Preserve transaction semantics. In PostgreSQL procedures, COMMIT and ROLLBACK are allowed; do not insert START TRANSACTION inside the procedure body.
6. Return ONLY executable PostgreSQL code. Do not add explanations or inline commentary.
7. Do not output NOW(3). Use NOW() .
8. Remove or fix MySQL-only syntax only when required for PostgreSQL compatibility.
9. BEGIN-END Keyword Rule:
- Do NOT remove BEGIN or END keywords from the input.
- Can Change logic in it but according to above mentioned rules only.
10.Format output procedure for better understanding.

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
CREATE OR REPLACE  PROCEDURE JHS_Delete_UserDetail_V1(
P_UserID VARCHAR(100),
P_CreatedBy VARCHAR(100),
P_GrouploginID	VARCHAR(100), IN OUT cur REFCURSOR, IN OUT cur2 REFCURSOR, IN OUT cur3 REFCURSOR, IN OUT cur4 REFCURSOR, IN OUT cur5 REFCURSOR, IN OUT cur6 REFCURSOR, IN OUT cur7 REFCURSOR
)
AS $$

	DECLARE V_MobileNO	VARCHAR(50);
    V_UserName VARCHAR(45);
    V_UD_ID BIGINT;
    U_C_ID BIGINT;
    V_C_ID BIGINT;
    V_UserType BIGINT;
    V_RoleID VARCHAR(64);
    V_FDelete SMALLINT;
    V_CUserType BIGINT;
    G_UserName VARCHAR(256);
 V_GM_Uid VARCHAR(100);
    V_GSA_Id BIGINT;
v_handler_invoked TEXT;

BEGIN
    
    DECLARE CONTINUE HANDLER FOR NOT FOUND
	BEGIN
		v_handler_invoked := 1;
	END;
        
    DECLARE EXIT HANDLER FOR SQLEXCEPTION,SQLWARNING
	BEGIN
		GET DIAGNOSTICS CONDITION 1
		@Var_Msg = Message_TEXT;
		ROLLBACK;
		INSERT INTO ErrorMsg(StoredProcedureName,Error_Msg) VALUES('JHS_Delete_UserDetail_V1', @Var_Msg);
		SELECT '400' AS "HTTP Status", '400' AS "Code", 'User is not created, please try again after sometime' AS "Status";
	END; 

	SELECT UD_ID,RMN, UserName,C_ID,UserType  INTO V_UD_ID ,V_MobileNO ,V_UserName ,U_C_ID,V_UserType FROM UserDetail WHERE UserId = P_UserID LIMIT 1;
    
    SELECT  C_ID,RoleID,UserType INTO V_C_ID,V_RoleID,V_CUserType  FROM UserDetail WHERe UserID =P_CreatedBy;
    
    IF(COALESCE(P_GrouploginID,'')<>'')THEN
	BEGIN				
		SELECT UserName INTO G_UserName FROM UserDetail WHERE UserType =13 AND  UserID = P_GrouploginID LIMIT 1;
		SELECT GM_Uid INTO V_GM_Uid FROM GroupAdminDetail WHERE GA_Name = G_UserName LIMIT 1;
		SELECT GSA_Id INTO V_GSA_Id FROM  GroupSiteAdminMap WHERE  GM_Uid = V_GM_Uid AND C_ID = V_C_ID LIMIT 1;
	END ;
	END IF;
    
	
	IF (COALESCE(V_UD_ID,'')='') THEN
	BEGIN		
		OPEN cur FOR SELECT '300' AS 'HTTP Status', 'OK' AS 'Code', 'User does not exist' AS 'Message', 'Warning' AS 'Status','' AS 'UserImagePath';
	END;
	ELSE IF(V_C_ID = U_C_ID)THEN
	BEGIN
    
		IF(V_UserType  <> 2)THEN
        BEGIN       
		 IF(COALESCE(P_GrouploginID,'')= '' OR V_CUserType = 2 )THEN
		 BEGIN
			IF(COALESCE(P_GrouploginID,'')= '' OR  (COALESCE(V_GSA_Id,0)<> 0) )THEN
			BEGIN 	
				SELECT COALESCE(FDelete,0) INTO V_FDelete FROM UserFeatureAccessRights where ModuleID = '74E67AAF-CF8B-442D-B519-53ABCBA16691' AND FeatureID = '29120b0c-4097-4c4f-a6ba-6305694171b1' AND RoleID = V_RoleID LIMIT 1;
				
                IF((V_CUserType <> 2 AND V_FDelete = 1) OR V_CUserType = 2) THEN
				BEGIN
					START TRANSACTION;
					INSERT INTO UserAsset_History(UAST_ID, AssetName, IMEI, PD_ID, C_ID, UserID)
					SELECT UAST_ID, AssetName, IMEI, PD_ID, C_ID, UserID FROM UserAsset 
					WHERE UserID = P_UserID ;					
					
					SQL_SAFE_UPDATES := 0;
					DELETE FROM UserAsset WHERE UserID = P_UserID;
				
					INSERT INTO UserDetail_History(UD_ID, UserId, UserName, Created, UserPassword, ApiPassword, IsDefaultPasswordChanged, 
					IsApproved, IsLockedOut, LastLogin, LastPasswordChange, LastLockout, FailedPasswordAttemptCount, Descr, UserType, 
					UserStatus, LastUpdated, IsLoggedIn, DisplayName, RegisteredSource, MailID, RMN, C_ID, DefaultMapType, DefaultMap, 
					CreatedBy, RoleID, IOT_UserID, UserImagePath,HasBranch,Passcode, Enabletripmonitoring, OTPLoginCount, OTPLginTime, AppType, AccessStatus, 
					FcmID, Make, DType, Version,OTPEntryTime, SuperID, Sub_SuperID_1, IsDefaultPasscodeChanged, Region, UserTag)
					SELECT UD_ID, UserId, UserName, Created, UserPassword, ApiPassword, IsDefaultPasswordChanged, 
					IsApproved, IsLockedOut, LastLogin, LastPasswordChange, LastLockout, FailedPasswordAttemptCount, Descr, UserType, 
					UserStatus, LastUpdated, IsLoggedIn, DisplayName, RegisteredSource, MailID, RMN, C_ID, DefaultMapType, DefaultMap, 
					CreatedBy, RoleID, IOT_UserID, UserImagePath,HasBranch,Passcode, Enabletripmonitoring, OTPLoginCount, OTPLginTime, AppType, AccessStatus, 
					FcmID, Make, DType, Version,OTPEntryTime, SuperID, Sub_SuperID_1, IsDefaultPasscodeChanged, Region, UserTag
					FROM UserDetail 
					WHERE UD_ID = V_UD_ID LIMIT 1;
					
					
					INSERT INTO AuditUserLog(UserName,Actions,CreatedBy,GrouploginID)
					VALUES(V_UserName,'Deleted',P_CreatedBy,P_GrouploginID);
					
					SQL_SAFE_UPDATES := 0;



                    DELETE FROM UserBranchMapping WHERE UserID = P_UserID;
                    DELETE FROM DeviceUserMap where UserID  = P_UserID;
                    DELETE FROM ClientGSTINDetail WHERE CreatedBy = P_UserID;
                    DELETE FROM UserElockEnable WHERE UserID  = P_UserID;
                    DELETE FROM OTPAuth WHERE UserName = V_UserName;
                    DELETE FROM OTPAuth WHERE RMN = V_MobileNO;
                    DELETE FROM UserAsset WHERE UserID = P_UserID;
                    DELETE FROM UserDetail WHERE UD_ID = V_UD_ID;
					
					SQL_SAFE_UPDATES := 0;
					UPDATE Onboardprofile
					SET Userprofile = 0
					WHERE MobileNo = V_MobileNO; 
					
					OPEN cur2 FOR SELECT '200' AS 'HTTP Status', 'OK' AS 'Code', 'User has been removed successfully' AS 'Message','Success' AS 'Status',
					UserImagePath FROM UserDetail_History WHERE UserID = P_UserID;
        
					COMMIT;
				END;
				ELSE
				BEGIN
						OPEN cur3 FOR SELECT '300' AS 'HTTP Status', 'User does not have permission to delete user' AS 'Message';
				END;
				END IF;
            END ;
            ELSE
            BEGIN
					OPEN cur4 FOR SELECT '300' AS 'HTTP Status', 'User not mapped to group admin' AS 'Message';
            END ;
            END IF ;
         END ;
         ELSE 
         BEGIN
			OPEN cur5 FOR SELECT '300' AS 'HTTP Status', 'Invalid user' AS 'Message';
         END ;
         END IF;
        END;
        ELSE 
        BEGIN
			OPEN cur6 FOR SELECT '300' AS 'HTTP Status', 'SiteAdmin cannot delete' AS 'Message';
        END ;
        END IF ;
                    
	END;
    ELSE 
    BEGIN 
		OPEN cur7 FOR SELECT '300' AS 'HTTP Status', 'Invalid loginid or userid not under this loginid' AS 'Message';
    END ;
    END IF ;
    END IF;
END;
$$ LANGUAGE plpgsql;
"""
    sqlines_procedure =  sqlines_procedure.replace(
    "sts, msg",
    "s.sts, s.msg INTO sts, msg"
    )

    sqlines_procedure =  sqlines_procedure.replace(
    "StatusMessage",
    "StatusMessage as s"
    )


    #sqlines_procedure =  sqlines_procedure.replace(
    #"OPEN cur FOR ",
    #""
    #)

    #sqlines_procedure =  sqlines_procedure.replace(
    #"IN OUT cur REFCURSOR",
    #""
    #)


    sqlines_procedure =  sqlines_procedure.replace(
    "UPPER(REPLACE(UUID(), '-', ''))",
    "upper(replace(gen_random_uuid()::text,'-',''))"
    )
    try:
        result = process_procedure(sqlines_procedure)
    except Exception as e:
        print(e)
        sqlines_procedure,i = dedupe_refcursor_params(sqlines_procedure)
        result = sqlines_procedure
    print("\n=== Final Output ===\n")
    print(result)
