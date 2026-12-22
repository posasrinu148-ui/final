-- ClearDoc Schema Reference 001 (PostgreSQL 13+) — NOT REQUIRED IN SESSION-ONLY MODE
-- Source: references/database-design/cleardoc_database_design_postgresql_mvp.pdf (Section 5)
--
-- Scope deltas applied for the current Telugu-only, no-account, temporary-session product:
--   1. Only Telugu ('te', 'Telugu') is seeded in `languages`.
--   2. No `users` or password tables exist. `owner_ref` (if this schema is ever enabled)
--      holds an ephemeral anonymous browser-session token — never a user account.
--   3. Default `delete_after` is shortened from 7 days to 30 minutes to match temporary
--      session-only retention.
--   4. In the active app, NO full document text is stored in PostgreSQL; all uploads,
--      page text, suggestions, and exports live temporarily inside a private per-session
--      directory and in-memory state, and are deleted on clear/delete/TTL expiry.
--   5. This file is preserved only for compatibility if a department later enables an
--      ephemeral PostgreSQL backing store for review transactions or exports.

CREATE TABLE IF NOT EXISTS languages (
    code varchar(3) PRIMARY KEY,
    name varchar(40) NOT NULL UNIQUE
);

INSERT INTO languages (code, name)
VALUES ('te', 'Telugu')
ON CONFLICT (code) DO NOTHING;

CREATE TABLE IF NOT EXISTS documents (
    id                      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_ref               varchar(128) NOT NULL, -- ephemeral anonymous session ID
    idempotency_key         varchar(128) NOT NULL,
    original_filename       varchar(255) NOT NULL,
    storage_key             text UNIQUE,
    mime_type               varchar(100) NOT NULL
                            CHECK (mime_type = 'application/pdf'),
    file_size_bytes         bigint NOT NULL CHECK (file_size_bytes > 0),
    sha256                  char(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    page_count              integer CHECK (page_count > 0),
    processing_status       varchar(20) NOT NULL DEFAULT 'uploaded'
                            CHECK (processing_status IN
                                ('uploaded', 'processing', 'ready', 'partial', 'failed')),
    error_code              varchar(50),
    language_code           varchar(3) REFERENCES languages(code) ON DELETE RESTRICT,
    language_confidence     numeric(5,4)
                            CHECK (language_confidence BETWEEN 0 AND 1),
    language_source         varchar(10) CHECK (language_source IN ('model', 'manual')),
    language_needs_review   boolean NOT NULL DEFAULT true,
    delete_after            timestamptz NOT NULL DEFAULT now() + interval '30 minutes',
    deleted_at              timestamptz,
    created_at              timestamptz NOT NULL DEFAULT now(),
    updated_at              timestamptz NOT NULL DEFAULT now(),
    UNIQUE (owner_ref, idempotency_key),
    CHECK (storage_key IS NOT NULL OR deleted_at IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_documents_owner
    ON documents (owner_ref, created_at DESC)
    WHERE deleted_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_documents_expiry
    ON documents (delete_after);

CREATE TABLE IF NOT EXISTS document_pages (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         uuid NOT NULL
                        REFERENCES documents(id) ON DELETE CASCADE,
    page_number         integer NOT NULL CHECK (page_number >= 1),
    extracted_text      text NOT NULL DEFAULT '',
    reviewed_text       text,
    extraction_method   varchar(20)
                        CHECK (extraction_method IN ('embedded_text', 'ocr')),
    ocr_confidence      numeric(5,4) CHECK (ocr_confidence BETWEEN 0 AND 1),
    needs_review        boolean NOT NULL DEFAULT false,
    width_pt            numeric(9,2) CHECK (width_pt > 0),
    height_pt           numeric(9,2) CHECK (height_pt > 0),
    rotation            smallint NOT NULL DEFAULT 0
                        CHECK (rotation IN (0, 90, 180, 270)),
    processing_status   varchar(20) NOT NULL DEFAULT 'pending'
                        CHECK (processing_status IN
                            ('pending', 'processing', 'ready', 'failed')),
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, page_number),
    UNIQUE (id, document_id),
    CHECK (processing_status <> 'ready' OR extraction_method IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS proofreading_suggestions (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         uuid NOT NULL,
    page_id             uuid NOT NULL,
    issue_type          varchar(20) NOT NULL CHECK (issue_type IN
                            ('spelling', 'grammar', 'punctuation',
                             'terminology', 'formatting')),
    original_text       text NOT NULL,
    proposed_correction text NOT NULL,
    final_text          text,
    explanation         text,
    confidence          numeric(5,4) CHECK (confidence BETWEEN 0 AND 1),
    language_code       varchar(3) NOT NULL
                        REFERENCES languages(code) ON DELETE RESTRICT,
    start_offset        integer NOT NULL CHECK (start_offset >= 0),
    end_offset          integer NOT NULL,
    bounding_boxes      jsonb CHECK (bounding_boxes IS NULL OR
                            jsonb_typeof(bounding_boxes->'rects') = 'array'),
    decision            varchar(10) NOT NULL DEFAULT 'pending' CHECK (decision IN
                            ('pending', 'accepted', 'edited', 'dismissed')),
    dedupe_key          char(64) NOT NULL,
    reviewed_at         timestamptz,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (page_id, document_id)
        REFERENCES document_pages (id, document_id) ON DELETE CASCADE,
    UNIQUE (document_id, dedupe_key),
    CHECK (end_offset >= start_offset),
    CHECK (
        (decision IN ('pending', 'dismissed') AND final_text IS NULL) OR
        (decision = 'accepted' AND final_text IS NOT NULL
            AND final_text = proposed_correction) OR
        (decision = 'edited' AND final_text IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_suggestions_page
    ON proofreading_suggestions (page_id, start_offset);

CREATE INDEX IF NOT EXISTS idx_suggestions_pending
    ON proofreading_suggestions (document_id, issue_type)
    WHERE decision = 'pending';

CREATE TABLE IF NOT EXISTS review_events (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    suggestion_id   uuid NOT NULL
                    REFERENCES proofreading_suggestions(id) ON DELETE CASCADE,
    request_id      uuid NOT NULL UNIQUE,
    action          varchar(10) NOT NULL
                    CHECK (action IN ('accept', 'edit', 'dismiss')),
    previous_text   text,
    new_text        text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CHECK ((action = 'edit' AND new_text IS NOT NULL) OR
           (action <> 'edit' AND new_text IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_events_suggestion
    ON review_events (suggestion_id, created_at);

CREATE TABLE IF NOT EXISTS exports (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     uuid NOT NULL
                    REFERENCES documents(id) ON DELETE CASCADE,
    idempotency_key varchar(128) NOT NULL,
    format          varchar(10) NOT NULL DEFAULT 'pdf'
                    CHECK (format IN ('pdf', 'txt')),
    status          varchar(12) NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    storage_key     text UNIQUE,
    error_code      varchar(50),
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, idempotency_key),
    CHECK (status <> 'ready' OR storage_key IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_exports_document
    ON exports (document_id, created_at DESC);

CREATE OR REPLACE FUNCTION touch_updated_at() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS t_documents ON documents;
CREATE TRIGGER t_documents BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

DROP TRIGGER IF EXISTS t_pages ON document_pages;
CREATE TRIGGER t_pages BEFORE UPDATE ON document_pages
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

DROP TRIGGER IF EXISTS t_suggestions ON proofreading_suggestions;
CREATE TRIGGER t_suggestions BEFORE UPDATE ON proofreading_suggestions
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();

DROP TRIGGER IF EXISTS t_exports ON exports;
CREATE TRIGGER t_exports BEFORE UPDATE ON exports
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();
