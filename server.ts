import 'dotenv/config';
import crypto from 'crypto';
import express from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  db,
  generateEmployeeId,
  generatePatientUid,
  initializeDatabase,
  logAudit,
  STORAGE_DIR,
} from './src/server/db.ts';
import {
  clearRememberMeCookie,
  createUserSession,
  extractAuthToken,
  findActiveUserBySessionToken,
  generateRecoveryKey,
  hashPassword,
  hashRecoveryKey,
  hashToken,
  requireAuth,
  requireRole,
  revokeAllUserSessions,
  revokeSessionByToken,
  setRememberMeCookie,
  verifyEnvAdminPasscode,
  verifyPassword,
  verifyRecoveryKey,
  type AuthenticatedRequest,
} from './src/server/auth.ts';
import { purgeDemoData } from './src/server/seed.ts';
import {
  computeModifiedFields,
  createEmptyStructuredFields,
  extractDocumentWithGeminiVision,
  normalizeStructuredFields,
  structureOcrWithGemini,
} from './src/server/ocrParser.ts';
import { classifyGeminiError } from './src/server/geminiError.ts';
import { simplifyReportWithGemini } from './src/server/simplifier.ts';
import type { DocumentType, StructuredDocumentFields, UserRole } from './src/types/phc.ts';

initializeDatabase();
purgeDemoData();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: '5mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const allowed = ['application/pdf', 'image/jpeg', 'image/png'];
    if (allowed.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error('Unsupported file type. Only PDF, JPG, and PNG documents are allowed.'));
    }
  },
});

function resolveSafeStoragePath(storedPath: string): string | null {
  const resolved = path.resolve(storedPath);
  if (!resolved.startsWith(STORAGE_DIR + path.sep)) {
    return null;
  }
  return resolved;
}

function getClientIp(req: express.Request): string {
  return (req.headers['x-forwarded-for'] as string)?.split(',')[0]?.trim() || req.ip || '';
}

const VALID_ROLES: UserRole[] = ['admin', 'nurse', 'doctor', 'staff'];

// ---------- Health ----------
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', service: 'PHC SmartCare' });
});

// ---------- Authentication & First-Run Facility Setup ----------
app.get('/api/auth/status', (_req, res) => {
  const userCount = (
    db.prepare(`SELECT COUNT(*) as count FROM users`).get() as { count: number }
  ).count;
  const adminCount = (
    db.prepare(`SELECT COUNT(*) as count FROM users WHERE role = 'admin'`).get() as {
      count: number;
    }
  ).count;
  res.json({
    needsBootstrap: adminCount === 0,
    totalUsers: userCount,
    hasEnvAdminPasscode: Boolean(process.env.ADMIN_PASSCODE?.trim()),
  });
});

app.get('/api/auth/session', (req, res) => {
  const { token } = extractAuthToken(req);
  if (!token) {
    res.json({ authenticated: false, user: null });
    return;
  }
  const user = findActiveUserBySessionToken(token);
  if (!user) {
    clearRememberMeCookie(res);
    res.json({ authenticated: false, user: null });
    return;
  }
  res.json({ authenticated: true, token, user });
});

app.post('/api/auth/bootstrap', (req, res) => {
  const adminCount = (
    db.prepare(`SELECT COUNT(*) as count FROM users WHERE role = 'admin'`).get() as {
      count: number;
    }
  ).count;

  if (adminCount > 0) {
    res.status(403).json({
      error: 'Public administrator registration is disabled because an administrator already exists.',
    });
    return;
  }

  const {
    adminName,
    adminUsername,
    adminEmail,
    adminPhone,
    adminPassword,
    adminConfirmPassword,
    joiningDate,
  } = req.body as {
    adminName?: string;
    adminUsername?: string;
    adminEmail?: string;
    adminPhone?: string;
    adminPassword?: string;
    adminConfirmPassword?: string;
    joiningDate?: string;
  };

  if (!adminName?.trim() || !adminEmail?.trim() || !adminPassword || adminPassword.length < 6) {
    res.status(400).json({
      error: 'Administrator full name, email, and password (minimum 6 characters) are required.',
    });
    return;
  }

  if (adminConfirmPassword !== undefined && adminPassword !== adminConfirmPassword) {
    res.status(400).json({
      error: 'Password and confirm password do not match.',
    });
    return;
  }

  const normalizedEmail = adminEmail.trim().toLowerCase();
  const normalizedUsername = (
    adminUsername?.trim() || normalizedEmail.split('@')[0]
  )
    .replace(/\s+/g, '')
    .toLowerCase();

  if (normalizedUsername.length < 3) {
    res.status(400).json({ error: 'Username must be at least 3 characters.' });
    return;
  }

  const employeeId = generateEmployeeId();
  const adminHash = hashPassword(adminPassword);
  const recoveryKey = generateRecoveryKey();
  const recoveryHash = hashRecoveryKey(recoveryKey);
  const joinDate = joiningDate?.trim() || new Date().toISOString().slice(0, 10);

  try {
    const info = db
      .prepare(
        `INSERT INTO users (
          employee_id, full_name, username, email, password_hash, role,
          designation, department, phone, joining_date, status, is_active, recovery_code_hash
        ) VALUES (?, ?, ?, ?, ?, 'admin', 'Facility Administrator', 'PHC Administration', ?, ?, 'Active', 1, ?)`
      )
      .run(
        employeeId,
        adminName.trim(),
        normalizedUsername,
        normalizedEmail,
        adminHash,
        (adminPhone || '').trim(),
        joinDate,
        recoveryHash
      );

    const adminId = Number(info.lastInsertRowid);
    const user = db
      .prepare(
        `SELECT id, employee_id, full_name, username, email, role, designation, department, phone, joining_date, status, is_active, created_at
         FROM users WHERE id = ?`
      )
      .get(adminId) as {
      id: number;
      employee_id: string;
      full_name: string;
      username: string;
      email: string;
      role: UserRole;
      designation: string;
      department: string;
      phone: string;
      joining_date: string;
      status: 'Active' | 'Inactive';
      is_active: number;
      created_at: string;
    };

    logAudit({
      userId: user.id,
      userEmail: user.email,
      userRole: user.role,
      action: 'FACILITY_BOOTSTRAP',
      entityType: 'users',
      entityId: user.id,
      details: `Initial PHC administrator (${user.employee_id}) created.`,
      ipAddress: getClientIp(req),
    });

    res.status(201).json({
      success: true,
      message: 'Administrator account created successfully. Please sign in.',
      user,
      recoveryKey,
    });
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : 'Failed to initialize administrator account.';
    res.status(400).json({ error: msg });
  }
});

app.post('/api/auth/login', (req, res) => {
  const { identifier, email, password, rememberMe } = req.body as {
    identifier?: string;
    email?: string;
    password?: string;
    rememberMe?: boolean;
  };

  const loginId = (identifier || email || '').trim().toLowerCase();
  if (!loginId || !password) {
    res.status(400).json({ error: 'Username/email and password are required.' });
    return;
  }

  const userRow = db
    .prepare(
      `SELECT id, employee_id, full_name, username, email, password_hash, role,
              designation, department, phone, joining_date, status, is_active, created_at
       FROM users WHERE LOWER(email) = ? OR LOWER(username) = ?`
    )
    .get(loginId, loginId) as
    | {
        id: number;
        employee_id: string;
        full_name: string;
        username: string;
        email: string;
        password_hash: string;
        role: UserRole;
        designation: string;
        department: string;
        phone: string;
        joining_date: string;
        status: 'Active' | 'Inactive';
        is_active: number;
        created_at: string;
      }
    | undefined;

  if (!userRow) {
    res.status(401).json({ error: 'Invalid credentials. Check your username/email and password.' });
    return;
  }

  if (userRow.is_active !== 1 || userRow.status !== 'Active') {
    res.status(403).json({
      error: 'This staff account has been deactivated by an administrator.',
    });
    return;
  }

  const passwordMatches =
    verifyPassword(password, userRow.password_hash) ||
    (userRow.role === 'admin' && verifyEnvAdminPasscode(password));

  if (!passwordMatches) {
    logAudit({
      userId: userRow.id,
      userEmail: userRow.email,
      userRole: userRow.role,
      action: 'LOGIN_FAILED',
      entityType: 'auth',
      entityId: userRow.id,
      details: 'Incorrect password attempt.',
      ipAddress: getClientIp(req),
    });
    res.status(401).json({ error: 'Invalid credentials. Check your username/email and password.' });
    return;
  }

  const remember = Boolean(rememberMe);
  const { rawToken, maxAgeSeconds } = createUserSession({
    userId: userRow.id,
    rememberMe: remember,
    ipAddress: getClientIp(req),
  });

  if (remember) {
    setRememberMeCookie(res, rawToken, maxAgeSeconds);
  } else {
    clearRememberMeCookie(res);
  }

  logAudit({
    userId: userRow.id,
    userEmail: userRow.email,
    userRole: userRow.role,
    action: 'LOGIN_SUCCESS',
    entityType: 'auth',
    entityId: userRow.id,
    details: `${userRow.role} signed into PHC SmartCare${remember ? ' (Remember Me enabled)' : ''}.`,
    ipAddress: getClientIp(req),
  });

  const { password_hash: _omit, ...safeUser } = userRow;
  res.json({ token: rawToken, user: safeUser });
});

app.post('/api/auth/logout', (req, res) => {
  const { token } = extractAuthToken(req);
  if (token) {
    const user = findActiveUserBySessionToken(token);
    revokeSessionByToken(token);
    if (user) {
      logAudit({
        userId: user.id,
        userEmail: user.email,
        userRole: user.role,
        action: 'LOGOUT',
        entityType: 'auth',
        entityId: user.id,
        details: `${user.role} signed out of PHC SmartCare.`,
        ipAddress: getClientIp(req),
      });
    }
  }
  clearRememberMeCookie(res);
  res.json({ success: true });
});

app.post('/api/auth/forgot-password/verify', (req, res) => {
  const { identifier, recoveryKey } = req.body as {
    identifier?: string;
    recoveryKey?: string;
  };

  const loginId = (identifier || '').trim().toLowerCase();
  const keyInput = (recoveryKey || '').trim();

  if (!loginId || !keyInput) {
    res.status(400).json({
      error: 'Username/email and Account Recovery Key (or Admin Passcode) are required.',
    });
    return;
  }

  const userRow = db
    .prepare(
      `SELECT id, employee_id, full_name, email, role, status, is_active, recovery_code_hash
       FROM users WHERE LOWER(email) = ? OR LOWER(username) = ?`
    )
    .get(loginId, loginId) as
    | {
        id: number;
        employee_id: string;
        full_name: string;
        email: string;
        role: UserRole;
        status: 'Active' | 'Inactive';
        is_active: number;
        recovery_code_hash: string;
      }
    | undefined;

  if (!userRow || userRow.is_active !== 1 || userRow.status !== 'Active') {
    res.status(401).json({
      error: 'Unable to verify account credentials. Check your username/email and recovery key.',
    });
    return;
  }

  const validRecovery =
    verifyRecoveryKey(keyInput, userRow.recovery_code_hash) ||
    (userRow.role === 'admin' && verifyEnvAdminPasscode(keyInput));

  if (!validRecovery) {
    logAudit({
      userId: userRow.id,
      userEmail: userRow.email,
      userRole: userRow.role,
      action: 'PASSWORD_RESET_VERIFICATION_FAILED',
      entityType: 'auth',
      entityId: userRow.id,
      details: 'Invalid recovery key during forgot-password attempt.',
      ipAddress: getClientIp(req),
    });
    res.status(401).json({
      error:
        'Invalid recovery key. Please check your Recovery Key or contact your PHC Administrator.',
    });
    return;
  }

  const rawResetToken = crypto.randomBytes(24).toString('hex');
  const tokenHash = hashToken(rawResetToken);
  const expiresAtIso = new Date(Date.now() + 15 * 60 * 1000).toISOString();

  db.prepare(
    `INSERT INTO password_reset_tokens (user_id, token_hash, expires_at)
     VALUES (?, ?, ?)`
  ).run(userRow.id, tokenHash, expiresAtIso);

  res.json({
    resetToken: rawResetToken,
    employeeId: userRow.employee_id,
    fullName: userRow.full_name,
    expiresInMinutes: 15,
  });
});

app.post('/api/auth/forgot-password/reset', (req, res) => {
  const { resetToken, newPassword, confirmPassword } = req.body as {
    resetToken?: string;
    newPassword?: string;
    confirmPassword?: string;
  };

  if (!resetToken || !newPassword || newPassword.length < 6) {
    res.status(400).json({
      error: 'Valid reset token and new password (minimum 6 characters) are required.',
    });
    return;
  }

  if (confirmPassword !== undefined && newPassword !== confirmPassword) {
    res.status(400).json({ error: 'New password and confirm password do not match.' });
    return;
  }

  const tokenHash = hashToken(resetToken);
  const resetRow = db
    .prepare(
      `SELECT pr.id, pr.user_id, pr.expires_at, pr.used_at, u.email, u.role
       FROM password_reset_tokens pr
       JOIN users u ON u.id = pr.user_id
       WHERE pr.token_hash = ?`
    )
    .get(tokenHash) as
    | {
        id: number;
        user_id: number;
        expires_at: string;
        used_at: string | null;
        email: string;
        role: UserRole;
      }
    | undefined;

  if (!resetRow || resetRow.used_at || new Date(resetRow.expires_at).getTime() <= Date.now()) {
    res.status(400).json({
      error: 'Password reset token is invalid or has expired. Please verify your recovery key again.',
    });
    return;
  }

  db.transaction(() => {
    db.prepare(`UPDATE users SET password_hash = ?, updated_at = datetime('now') WHERE id = ?`).run(
      hashPassword(newPassword),
      resetRow.user_id
    );
    db.prepare(`UPDATE password_reset_tokens SET used_at = datetime('now') WHERE id = ?`).run(
      resetRow.id
    );
    revokeAllUserSessions(resetRow.user_id);
  })();

  logAudit({
    userId: resetRow.user_id,
    userEmail: resetRow.email,
    userRole: resetRow.role,
    action: 'PASSWORD_RESET_SELF_SERVICE',
    entityType: 'users',
    entityId: resetRow.user_id,
    details: 'Password reset completed via verified recovery key.',
    ipAddress: getClientIp(req),
  });

  res.json({
    success: true,
    message: 'Password reset successfully. Please sign in with your new password.',
  });
});

app.post('/api/auth/recovery-key/regenerate', requireAuth, (req: AuthenticatedRequest, res) => {
  const newRecoveryKey = generateRecoveryKey();
  const recoveryHash = hashRecoveryKey(newRecoveryKey);

  db.prepare(`UPDATE users SET recovery_code_hash = ?, updated_at = datetime('now') WHERE id = ?`).run(
    recoveryHash,
    req.authUser!.id
  );

  logAudit({
    userId: req.authUser!.id,
    userEmail: req.authUser!.email,
    userRole: req.authUser!.role,
    action: 'RECOVERY_KEY_REGENERATED',
    entityType: 'users',
    entityId: req.authUser!.id,
    details: 'User generated a new account recovery key.',
    ipAddress: getClientIp(req),
  });

  res.json({ recoveryKey: newRecoveryKey });
});

app.get('/api/auth/me', requireAuth, (req: AuthenticatedRequest, res) => {
  const user = db
    .prepare(
      `SELECT id, employee_id, full_name, username, email, role, designation, department, phone, joining_date, status, is_active, created_at
       FROM users WHERE id = ?`
    )
    .get(req.authUser!.id);
  res.json({ user });
});

app.post('/api/auth/change-password', requireAuth, (req: AuthenticatedRequest, res) => {
  const { currentPassword, newPassword } = req.body as {
    currentPassword?: string;
    newPassword?: string;
  };
  if (!currentPassword || !newPassword || newPassword.length < 6) {
    res.status(400).json({ error: 'Current password and new password (min 6 chars) are required.' });
    return;
  }
  const userRow = db
    .prepare(`SELECT id, password_hash FROM users WHERE id = ?`)
    .get(req.authUser!.id) as { id: number; password_hash: string } | undefined;

  if (!userRow || !verifyPassword(currentPassword, userRow.password_hash)) {
    res.status(400).json({ error: 'Current password is incorrect.' });
    return;
  }

  db.prepare(`UPDATE users SET password_hash = ?, updated_at = datetime('now') WHERE id = ?`).run(
    hashPassword(newPassword),
    req.authUser!.id
  );

  logAudit({
    userId: req.authUser!.id,
    userEmail: req.authUser!.email,
    userRole: req.authUser!.role,
    action: 'PASSWORD_CHANGED',
    entityType: 'users',
    entityId: req.authUser!.id,
    details: 'User updated account password.',
    ipAddress: getClientIp(req),
  });

  res.json({ success: true });
});

// ---------- Dashboard ----------
app.get('/api/dashboard', requireAuth, (_req, res) => {
  const today = new Date().toISOString().slice(0, 10);

  const totalPatients = (
    db.prepare(`SELECT COUNT(*) as c FROM patients WHERE is_archived = 0`).get() as { c: number }
  ).c;
  const totalStaff = (
    db.prepare(`SELECT COUNT(*) as c FROM users WHERE is_active = 1`).get() as { c: number }
  ).c;
  const totalDocuments = (
    db.prepare(`SELECT COUNT(*) as c FROM documents`).get() as { c: number }
  ).c;
  const awaitingVerification = (
    db
      .prepare(`SELECT COUNT(*) as c FROM documents WHERE verification_status = 'Pending'`)
      .get() as { c: number }
  ).c;
  const todayVisits = (
    db.prepare(`SELECT COUNT(*) as c FROM visits WHERE visit_date = ?`).get(today) as {
      c: number;
    }
  ).c;
  const openAlerts = (
    db.prepare(`SELECT COUNT(*) as c FROM notifications WHERE is_completed = 0`).get() as {
      c: number;
    }
  ).c;

  const recentRegistrations = db
    .prepare(
      `SELECT id, patient_uid, full_name, age, gender, phone, registration_date
       FROM patients WHERE is_archived = 0 ORDER BY id DESC LIMIT 6`
    )
    .all();

  const recentDocuments = db
    .prepare(
      `SELECT d.id, d.patient_id, p.patient_uid, p.full_name as patient_name,
              d.title, d.document_type, d.processing_status, d.verification_status,
              d.upload_date
       FROM documents d
       JOIN patients p ON p.id = d.patient_id
       ORDER BY d.id DESC LIMIT 6`
    )
    .all();

  const pendingVerificationTasks = db
    .prepare(
      `SELECT d.id, d.patient_id, p.patient_uid, p.full_name as patient_name,
              d.title, d.document_type, d.processing_status, d.upload_date
       FROM documents d
       JOIN patients p ON p.id = d.patient_id
       WHERE d.verification_status = 'Pending'
       ORDER BY d.id DESC LIMIT 8`
    )
    .all();

  const recentVisits = db
    .prepare(
      `SELECT v.id, v.patient_id, p.patient_uid, p.full_name as patient_name,
              v.visit_date, v.visit_type, v.chief_complaint, v.assigned_staff_name
       FROM visits v
       JOIN patients p ON p.id = v.patient_id
       ORDER BY v.visit_date DESC, v.id DESC LIMIT 6`
    )
    .all();

  res.json({
    metrics: {
      totalPatients,
      totalStaff,
      totalDocuments,
      awaitingVerification,
      todayVisits,
      openAlerts,
    },
    recentRegistrations,
    recentDocuments,
    pendingVerificationTasks,
    recentVisits,
  });
});

// ---------- Global Search ----------
app.get('/api/search', requireAuth, (req, res) => {
  const q = String(req.query.q ?? '').trim();
  if (!q) {
    res.json({ patients: [], documents: [] });
    return;
  }
  const like = `%${q}%`;

  const patients = db
    .prepare(
      `SELECT id, patient_uid, full_name, age, gender, phone, registration_date
       FROM patients
       WHERE is_archived = 0
         AND (patient_uid LIKE ? OR full_name LIKE ? OR phone LIKE ?)
       ORDER BY id DESC LIMIT 12`
    )
    .all(like, like, like);

  const documents = db
    .prepare(
      `SELECT d.id, d.patient_id, p.patient_uid, p.full_name as patient_name,
              d.title, d.document_type, d.original_filename, d.verification_status, d.upload_date
       FROM documents d
       JOIN patients p ON p.id = d.patient_id
       WHERE p.is_archived = 0
         AND (d.title LIKE ? OR d.original_filename LIKE ? OR p.patient_uid LIKE ? OR p.full_name LIKE ?)
       ORDER BY d.id DESC LIMIT 12`
    )
    .all(like, like, like, like);

  res.json({ patients, documents });
});

// ---------- Patients Module ----------
app.get('/api/patients', requireAuth, (req, res) => {
  const search = String(req.query.q ?? '').trim();
  const includeArchived = req.query.archived === '1';

  let sql = `
    SELECT p.*,
      (SELECT COUNT(*) FROM documents d WHERE d.patient_id = p.id) as document_count,
      (SELECT COUNT(*) FROM visits v WHERE v.patient_id = p.id) as visit_count
    FROM patients p
    WHERE 1=1
  `;
  const params: unknown[] = [];

  if (!includeArchived) {
    sql += ` AND p.is_archived = 0`;
  }
  if (search) {
    const like = `%${search}%`;
    sql += ` AND (p.patient_uid LIKE ? OR p.full_name LIKE ? OR p.phone LIKE ?)`;
    params.push(like, like, like);
  }
  sql += ` ORDER BY p.id DESC`;

  const patients = db.prepare(sql).all(...params);
  res.json({ patients });
});

app.post(
  '/api/patients',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const {
      full_name,
      dob,
      age,
      gender,
      phone,
      address,
      emergency_contact,
      blood_group,
      allergies,
      registration_date,
      initial_visit_complaint,
      initial_visit_type,
    } = req.body as {
      full_name?: string;
      dob?: string;
      age?: number | string;
      gender?: 'Female' | 'Male' | 'Other';
      phone?: string;
      address?: string;
      emergency_contact?: string;
      blood_group?: string;
      allergies?: string;
      registration_date?: string;
      initial_visit_complaint?: string;
      initial_visit_type?: string;
    };

    if (!full_name?.trim() || !phone?.trim() || !gender) {
      res.status(400).json({ error: 'Full name, gender, and phone number are required.' });
      return;
    }

    let computedAge: number | null =
      age !== undefined && age !== '' && !Number.isNaN(Number(age)) ? Number(age) : null;
    if (computedAge === null && dob) {
      const birthDate = new Date(dob);
      if (!Number.isNaN(birthDate.getTime())) {
        const diff = Date.now() - birthDate.getTime();
        computedAge = Math.max(0, Math.floor(diff / (365.25 * 24 * 60 * 60 * 1000)));
      }
    }
    if (computedAge === null) {
      res.status(400).json({ error: 'Please provide either age or date of birth.' });
      return;
    }

    const regDate = registration_date?.trim() || new Date().toISOString().slice(0, 10);
    const patientUid = generatePatientUid();

    const tx = db.transaction(() => {
      const info = db
        .prepare(
          `INSERT INTO patients (
            patient_uid, full_name, dob, age, gender, phone, address,
            emergency_contact, blood_group, allergies, registration_date, is_archived, is_demo, created_by
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)`
        )
        .run(
          patientUid,
          full_name.trim(),
          dob || null,
          computedAge,
          gender,
          phone.trim(),
          (address || '').trim(),
          (emergency_contact || '').trim(),
          (blood_group || '').trim(),
          (allergies || 'None reported').trim(),
          regDate,
          req.authUser!.id
        );

      const patientId = Number(info.lastInsertRowid);

      db.prepare(
        `INSERT INTO patient_register (
          patient_id, patient_uid, patient_name, age, gender, phone, registration_date, verified_by_staff
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        patientId,
        patientUid,
        full_name.trim(),
        computedAge,
        gender,
        phone.trim(),
        regDate,
        req.authUser!.fullName
      );

      if (initial_visit_complaint?.trim()) {
        db.prepare(
          `INSERT INTO visits (
            patient_id, visit_date, visit_type, chief_complaint, vitals_json,
            visit_details, assigned_staff_id, assigned_staff_name, is_demo
          ) VALUES (?, ?, ?, ?, '{}', ?, ?, ?, 0)`
        ).run(
          patientId,
          regDate,
          initial_visit_type || 'Registration & Intake',
          initial_visit_complaint.trim(),
          initial_visit_complaint.trim(),
          req.authUser!.id,
          req.authUser!.fullName
        );
      }

      if (!emergency_contact?.trim() || !address?.trim()) {
        db.prepare(
          `INSERT INTO notifications (
            alert_type, title, message, patient_id, severity
          ) VALUES ('missing_patient_info', ?, ?, ?, 'warning')`
        ).run(
          'Incomplete Patient Contact Information',
          `Patient ${full_name.trim()} (${patientUid}) is missing ${!emergency_contact?.trim() ? 'emergency contact' : 'residential address'}.`,
          patientId
        );
      }

      return patientId;
    });

    const patientId = tx();
    const patient = db.prepare(`SELECT * FROM patients WHERE id = ?`).get(patientId);

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'PATIENT_REGISTERED',
      entityType: 'patients',
      entityId: patientId,
      details: `Registered patient ${full_name.trim()} (${patientUid}).`,
      ipAddress: getClientIp(req),
    });

    res.status(201).json({ patient });
  }
);

app.get('/api/patients/:id', requireAuth, (req, res) => {
  const patientId = Number(req.params.id);
  const patient = db.prepare(`SELECT * FROM patients WHERE id = ?`).get(patientId);
  if (!patient) {
    res.status(404).json({ error: 'Patient record not found.' });
    return;
  }

  const visits = db
    .prepare(`SELECT * FROM visits WHERE patient_id = ? ORDER BY visit_date DESC, id DESC`)
    .all(patientId);

  const documents = db
    .prepare(
      `SELECT d.*,
              u1.full_name as uploaded_by_name,
              u2.full_name as verified_by_name
       FROM documents d
       LEFT JOIN users u1 ON u1.id = d.uploaded_by
       LEFT JOIN users u2 ON u2.id = d.verified_by
       WHERE d.patient_id = ?
       ORDER BY d.upload_date DESC, d.id DESC`
    )
    .all(patientId) as Array<Record<string, unknown>>;

  const extractionStmt = db.prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`);
  const docsWithExtractions = documents.map((d) => ({
    ...d,
    extraction: extractionStmt.get(d.id as number) || null,
  }));

  const summaries = db
    .prepare(
      `SELECT rs.*, d.title as document_title, d.document_type
       FROM report_summaries rs
       JOIN documents d ON d.id = rs.document_id
       WHERE rs.patient_id = ?
       ORDER BY rs.id DESC`
    )
    .all(patientId);

  res.json({
    patient,
    visits,
    documents: docsWithExtractions,
    summaries,
  });
});

app.put(
  '/api/patients/:id',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const patientId = Number(req.params.id);
    const existing = db.prepare(`SELECT * FROM patients WHERE id = ?`).get(patientId) as
      | { id: number; patient_uid: string }
      | undefined;
    if (!existing) {
      res.status(404).json({ error: 'Patient record not found.' });
      return;
    }

    const {
      full_name,
      dob,
      age,
      gender,
      phone,
      address,
      emergency_contact,
      blood_group,
      allergies,
    } = req.body as {
      full_name?: string;
      dob?: string;
      age?: number | string;
      gender?: 'Female' | 'Male' | 'Other';
      phone?: string;
      address?: string;
      emergency_contact?: string;
      blood_group?: string;
      allergies?: string;
    };

    if (!full_name?.trim() || !phone?.trim() || !gender) {
      res.status(400).json({ error: 'Full name, gender, and phone are required.' });
      return;
    }

    const numericAge = age !== undefined && age !== '' ? Number(age) : null;

    db.transaction(() => {
      db.prepare(
        `UPDATE patients
         SET full_name = ?, dob = ?, age = ?, gender = ?, phone = ?, address = ?,
             emergency_contact = ?, blood_group = ?, allergies = ?, updated_at = datetime('now')
         WHERE id = ?`
      ).run(
        full_name.trim(),
        dob || null,
        numericAge,
        gender,
        phone.trim(),
        (address || '').trim(),
        (emergency_contact || '').trim(),
        (blood_group || '').trim(),
        (allergies || '').trim(),
        patientId
      );

      db.prepare(
        `UPDATE patient_register
         SET patient_name = ?, age = ?, gender = ?, phone = ?
         WHERE patient_id = ?`
      ).run(full_name.trim(), numericAge, gender, phone.trim(), patientId);

      if (emergency_contact?.trim()) {
        db.prepare(
          `UPDATE notifications
           SET is_completed = 1, completed_by = ?, completed_at = datetime('now')
           WHERE patient_id = ? AND alert_type = 'missing_patient_info' AND is_completed = 0`
        ).run(req.authUser!.id, patientId);
      }
    })();

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'PATIENT_UPDATED',
      entityType: 'patients',
      entityId: patientId,
      details: `Updated demographics for ${existing.patient_uid}.`,
      ipAddress: getClientIp(req),
    });

    const patient = db.prepare(`SELECT * FROM patients WHERE id = ?`).get(patientId);
    res.json({ patient });
  }
);

app.patch(
  '/api/patients/:id/archive',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const patientId = Number(req.params.id);
    const { archived } = req.body as { archived?: boolean };
    const val = archived ? 1 : 0;

    const info = db
      .prepare(`UPDATE patients SET is_archived = ?, updated_at = datetime('now') WHERE id = ?`)
      .run(val, patientId);

    if (info.changes === 0) {
      res.status(404).json({ error: 'Patient record not found.' });
      return;
    }

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: val ? 'PATIENT_ARCHIVED' : 'PATIENT_RESTORED',
      entityType: 'patients',
      entityId: patientId,
      details: val ? 'Archived patient record.' : 'Restored archived patient record.',
      ipAddress: getClientIp(req),
    });

    res.json({ success: true, is_archived: val });
  }
);

app.delete(
  '/api/patients/:id',
  requireAuth,
  requireRole('admin'),
  (req: AuthenticatedRequest, res) => {
    const patientId = Number(req.params.id);
    const docs = db
      .prepare(`SELECT storage_path FROM documents WHERE patient_id = ?`)
      .all(patientId) as Array<{ storage_path: string }>;

    const info = db.prepare(`DELETE FROM patients WHERE id = ?`).run(patientId);
    if (info.changes === 0) {
      res.status(404).json({ error: 'Patient record not found.' });
      return;
    }

    for (const d of docs) {
      const safePath = resolveSafeStoragePath(d.storage_path);
      if (safePath && fs.existsSync(safePath)) {
        try {
          fs.unlinkSync(safePath);
        } catch {
          // ignore
        }
      }
    }

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'PATIENT_DELETED',
      entityType: 'patients',
      entityId: patientId,
      details: 'Permanently deleted patient record (Admin).',
      ipAddress: getClientIp(req),
    });

    res.json({ success: true });
  }
);

app.post(
  '/api/patients/:id/visits',
  requireAuth,
  requireRole('admin', 'nurse', 'doctor'),
  (req: AuthenticatedRequest, res) => {
    const patientId = Number(req.params.id);
    const patient = db.prepare(`SELECT id, full_name FROM patients WHERE id = ?`).get(patientId) as
      | { id: number; full_name: string }
      | undefined;

    if (!patient) {
      res.status(404).json({ error: 'Patient record not found.' });
      return;
    }

    const { visit_date, visit_type, chief_complaint, vitals, visit_details } = req.body as {
      visit_date?: string;
      visit_type?: string;
      chief_complaint?: string;
      vitals?: Record<string, string>;
      visit_details?: string;
    };

    if (!visit_details?.trim()) {
      res.status(400).json({ error: 'Visit details are required.' });
      return;
    }

    const info = db
      .prepare(
        `INSERT INTO visits (
          patient_id, visit_date, visit_type, chief_complaint, vitals_json,
          visit_details, assigned_staff_id, assigned_staff_name, is_demo
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)`
      )
      .run(
        patientId,
        visit_date?.trim() || new Date().toISOString().slice(0, 10),
        (visit_type || 'Outpatient Consultation').trim(),
        (chief_complaint || '').trim(),
        JSON.stringify(vitals || {}),
        visit_details.trim(),
        req.authUser!.id,
        req.authUser!.fullName
      );

    const visit = db.prepare(`SELECT * FROM visits WHERE id = ?`).get(Number(info.lastInsertRowid));

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'VISIT_RECORDED',
      entityType: 'visits',
      entityId: Number(info.lastInsertRowid),
      details: `Logged visit for ${patient.full_name}.`,
      ipAddress: getClientIp(req),
    });

    res.status(201).json({ visit });
  }
);

// ---------- Documents & OCR Pipeline ----------
app.get('/api/documents', requireAuth, (req, res) => {
  const search = String(req.query.q ?? '').trim();
  const docType = String(req.query.type ?? '').trim();
  const dateFilter = String(req.query.date ?? '').trim();
  const verificationStatus = String(req.query.status ?? '').trim();
  const sortOrder = req.query.sort === 'oldest' ? 'ASC' : 'DESC';

  let sql = `
    SELECT d.*,
           p.patient_uid, p.full_name as patient_name,
           u1.full_name as uploaded_by_name,
           u2.full_name as verified_by_name
    FROM documents d
    JOIN patients p ON p.id = d.patient_id
    LEFT JOIN users u1 ON u1.id = d.uploaded_by
    LEFT JOIN users u2 ON u2.id = d.verified_by
    WHERE p.is_archived = 0
  `;
  const params: unknown[] = [];

  if (search) {
    const like = `%${search}%`;
    sql += ` AND (p.full_name LIKE ? OR p.patient_uid LIKE ? OR d.title LIKE ? OR d.original_filename LIKE ?)`;
    params.push(like, like, like, like);
  }
  if (docType && docType !== 'All') {
    sql += ` AND d.document_type = ?`;
    params.push(docType);
  }
  if (dateFilter) {
    sql += ` AND d.upload_date = ?`;
    params.push(dateFilter);
  }
  if (verificationStatus && verificationStatus !== 'All') {
    sql += ` AND d.verification_status = ?`;
    params.push(verificationStatus);
  }

  sql += ` ORDER BY d.upload_date ${sortOrder}, d.id ${sortOrder}`;

  const docs = db.prepare(sql).all(...params) as Array<Record<string, unknown>>;
  const extStmt = db.prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`);
  const documents = docs.map((d) => ({
    ...d,
    extraction: extStmt.get(d.id as number) || null,
  }));

  res.json({ documents });
});

app.post(
  '/api/documents/upload',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req, res, next) => {
    upload.single('file')(req, res, (err) => {
      if (err) {
        res.status(400).json({ error: err.message });
        return;
      }
      next();
    });
  },
  (req: AuthenticatedRequest, res) => {
    const file = req.file;
    if (!file) {
      res.status(400).json({ error: 'Please select a PDF, JPG, or PNG file to upload.' });
      return;
    }

    const { patientId, title, documentType, allowDuplicate } = req.body as {
      patientId?: string;
      title?: string;
      documentType?: DocumentType;
      allowDuplicate?: string;
    };

    const pid = Number(patientId);
    const patient = db
      .prepare(`SELECT id, patient_uid, full_name FROM patients WHERE id = ? AND is_archived = 0`)
      .get(pid) as { id: number; patient_uid: string; full_name: string } | undefined;

    if (!patient) {
      res.status(400).json({ error: 'Please select a valid active patient.' });
      return;
    }

    const fileHash = crypto.createHash('sha256').update(file.buffer).digest('hex');

    if (allowDuplicate !== 'true') {
      const dup = db
        .prepare(
          `SELECT id, title, upload_date FROM documents WHERE patient_id = ? AND file_hash = ?`
        )
        .get(pid, fileHash) as { id: number; title: string; upload_date: string } | undefined;

      if (dup) {
        res.status(409).json({
          error: `Duplicate document detected: "${dup.title}" (uploaded ${dup.upload_date}) has the exact same file contents for this patient.`,
          existingDocumentId: dup.id,
        });
        return;
      }
    }

    const ext =
      file.mimetype === 'application/pdf'
        ? '.pdf'
        : file.mimetype === 'image/png'
          ? '.png'
          : '.jpg';
    const safeFilename = `${crypto.randomBytes(16).toString('hex')}${ext}`;
    const storagePath = path.join(STORAGE_DIR, safeFilename);
    fs.writeFileSync(storagePath, file.buffer);

    const today = new Date().toISOString().slice(0, 10);
    const docTitle = title?.trim() || file.originalname.replace(/\.[^.]+$/, '');
    const docType: DocumentType = documentType || 'Laboratory Report';

    const info = db
      .prepare(
        `INSERT INTO documents (
          patient_id, title, document_type, original_filename, mime_type, file_size,
          file_hash, storage_path, processing_status, verification_status, uploaded_by, upload_date, is_demo
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Uploaded', 'Pending', ?, ?, 0)`
      )
      .run(
        pid,
        docTitle,
        docType,
        file.originalname,
        file.mimetype,
        file.size,
        fileHash,
        storagePath,
        req.authUser!.id,
        today
      );

    const documentId = Number(info.lastInsertRowid);

    db.prepare(
      `INSERT INTO notifications (
        alert_type, title, message, patient_id, document_id, severity
      ) VALUES ('recent_upload', ?, ?, ?, ?, 'info')`
    ).run(
      'New Document Uploaded',
      `"${docTitle}" (${docType}) was uploaded for ${patient.full_name} (${patient.patient_uid}).`,
      pid,
      documentId
    );

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_UPLOADED',
      entityType: 'documents',
      entityId: documentId,
      details: `Uploaded ${file.originalname} for ${patient.patient_uid}.`,
      ipAddress: getClientIp(req),
    });

    const document = db.prepare(`SELECT * FROM documents WHERE id = ?`).get(documentId);
    res.status(201).json({ document });
  }
);

app.get('/api/documents/:id', requireAuth, (req, res) => {
  const docId = Number(req.params.id);
  const document = db
    .prepare(
      `SELECT d.*, p.patient_uid, p.full_name as patient_name,
              u1.full_name as uploaded_by_name,
              u2.full_name as verified_by_name
       FROM documents d
       JOIN patients p ON p.id = d.patient_id
       LEFT JOIN users u1 ON u1.id = d.uploaded_by
       LEFT JOIN users u2 ON u2.id = d.verified_by
       WHERE d.id = ?`
    )
    .get(docId);

  if (!document) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  const extraction = db
    .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
    .get(docId);

  const auditTrail = db
    .prepare(
      `SELECT * FROM audit_logs
       WHERE entity_type = 'documents' AND entity_id = ?
       ORDER BY id DESC LIMIT 30`
    )
    .all(String(docId));

  res.json({ document, extraction: extraction || null, auditTrail });
});

app.get('/api/documents/:id/file', requireAuth, (req, res) => {
  const docId = Number(req.params.id);
  const doc = db
    .prepare(`SELECT original_filename, mime_type, storage_path FROM documents WHERE id = ?`)
    .get(docId) as
    | { original_filename: string; mime_type: string; storage_path: string }
    | undefined;

  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  const safePath = resolveSafeStoragePath(doc.storage_path);
  if (!safePath || !fs.existsSync(safePath)) {
    res.status(404).json({ error: 'Stored document file is missing on server.' });
    return;
  }

  res.setHeader('Content-Type', doc.mime_type);
  res.setHeader(
    'Content-Disposition',
    `inline; filename="${doc.original_filename.replace(/"/g, '')}"`
  );
  res.sendFile(safePath);
});

app.post(
  '/api/documents/:id/extraction',
  requireAuth,
  requireRole('admin', 'nurse'),
  async (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(
        `SELECT d.*, p.full_name as patient_name, p.patient_uid
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         WHERE d.id = ?`
      )
      .get(docId) as
      | {
          id: number;
          patient_id: number;
          patient_name: string;
          patient_uid: string;
          title: string;
          document_type: DocumentType;
        }
      | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }

    const { rawText, ocrConfidence, ocrFailed, failureReason } = req.body as {
      rawText?: string;
      ocrConfidence?: number;
      ocrFailed?: boolean;
      failureReason?: string;
    };

    if (ocrFailed) {
      db.prepare(`UPDATE documents SET processing_status = 'OCR Failed' WHERE id = ?`).run(docId);
      db.prepare(
        `INSERT INTO notifications (
          alert_type, title, message, patient_id, document_id, severity
        ) VALUES ('ocr_failed', ?, ?, ?, ?, 'urgent')`
      ).run(
        'OCR Extraction Failed',
        `OCR failed on "${doc.title}" for ${doc.patient_name} (${doc.patient_uid}): ${failureReason || 'Unreadable scan.'}`,
        doc.patient_id,
        docId
      );
      res.status(200).json({ status: 'OCR Failed' });
      return;
    }

    db.prepare(`UPDATE documents SET processing_status = 'Processing' WHERE id = ?`).run(docId);

    const structured = await structureOcrWithGemini(
      rawText || '',
      doc.patient_name,
      doc.document_type
    );

    db.transaction(() => {
      db.prepare(
        `INSERT INTO extracted_document_data (
          document_id, raw_ocr_text, ocr_confidence, detected_doc_type,
          structured_fields_json, verified_fields_json, is_verified, edited_by, updated_at
        ) VALUES (?, ?, ?, ?, ?, NULL, 0, ?, datetime('now'))
        ON CONFLICT(document_id) DO UPDATE SET
          raw_ocr_text = excluded.raw_ocr_text,
          ocr_confidence = excluded.ocr_confidence,
          detected_doc_type = excluded.detected_doc_type,
          structured_fields_json = excluded.structured_fields_json,
          verified_fields_json = NULL,
          is_verified = 0,
          edited_by = excluded.edited_by,
          updated_at = datetime('now')`
      ).run(
        docId,
        rawText || '',
        ocrConfidence ?? null,
        structured.detectedType,
        JSON.stringify(structured.fields),
        req.authUser!.id
      );

      db.prepare(
        `UPDATE documents
         SET document_type = ?, processing_status = 'Awaiting Verification', verification_status = 'Pending'
         WHERE id = ?`
      ).run(structured.detectedType, docId);

      const existingAlert = db
        .prepare(
          `SELECT id FROM notifications WHERE document_id = ? AND alert_type = 'awaiting_verification' AND is_completed = 0`
        )
        .get(docId);

      if (!existingAlert) {
        db.prepare(
          `INSERT INTO notifications (
            alert_type, title, message, patient_id, document_id, severity
          ) VALUES ('awaiting_verification', ?, ?, ?, ?, 'warning')`
        ).run(
          'Document Awaiting Nurse Verification',
          `OCR extraction completed for "${doc.title}" (${doc.patient_name}). Please verify extracted data before adding to official record.`,
          doc.patient_id,
          docId
        );
      }
    })();

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_OCR_EXTRACTED',
      entityType: 'documents',
      entityId: docId,
      details: `OCR extracted (${structured.detectedType}, ${structured.fields.testMetrics.length} lab parameters, ${(structured.fields.medicationItems || []).length} medications), awaiting nurse verification.`,
      ipAddress: getClientIp(req),
    });

    const extraction = db
      .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
      .get(docId);
    const updatedDoc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name,
                u1.full_name as uploaded_by_name, u2.full_name as verified_by_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         LEFT JOIN users u1 ON u1.id = d.uploaded_by
         LEFT JOIN users u2 ON u2.id = d.verified_by
         WHERE d.id = ?`
      )
      .get(docId);
    const auditTrail = db
      .prepare(
        `SELECT * FROM audit_logs WHERE entity_type = 'documents' AND entity_id = ? ORDER BY id DESC LIMIT 30`
      )
      .all(String(docId));

    res.json({
      document: updatedDoc,
      extraction,
      auditTrail,
      usedGeminiStructuring: structured.usedGemini,
      geminiWarning: structured.geminiWarning || null,
    });
  }
);

app.patch(
  '/api/documents/:id/extraction',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         WHERE d.id = ?`
      )
      .get(docId) as
      | {
          id: number;
          patient_id: number;
          patient_uid: string;
          patient_name: string;
          title: string;
          document_type: DocumentType;
          processing_status: string;
          verification_status: string;
        }
      | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }

    const { title, documentType, editedFields, rawOcrText } = req.body as {
      title?: string;
      documentType?: DocumentType;
      editedFields?: StructuredDocumentFields;
      rawOcrText?: string;
    };

    if (!editedFields) {
      res.status(400).json({ error: 'Edited structured fields are required.' });
      return;
    }

    const normalizedEdited = normalizeStructuredFields(editedFields);
    const finalType = documentType || doc.document_type;
    const finalTitle = title?.trim() || doc.title;

    const existingExtraction = db
      .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
      .get(docId) as { structured_fields_json: string } | undefined;

    let originalFields = createEmptyStructuredFields();
    if (existingExtraction?.structured_fields_json) {
      try {
        originalFields = normalizeStructuredFields(
          JSON.parse(existingExtraction.structured_fields_json)
        );
      } catch {
        // keep empty
      }
    }

    const modifiedFields = computeModifiedFields(originalFields, normalizedEdited);
    if (finalTitle !== doc.title) modifiedFields.unshift('Document Title');
    if (finalType !== doc.document_type) modifiedFields.unshift('Document Category');

    db.transaction(() => {
      db.prepare(
        `UPDATE documents
         SET title = ?, document_type = ?,
             processing_status = CASE WHEN verification_status = 'Verified' THEN 'Verified' ELSE 'Awaiting Verification' END
         WHERE id = ?`
      ).run(finalTitle, finalType, docId);

      db.prepare(
        `INSERT INTO extracted_document_data (
          document_id, raw_ocr_text, detected_doc_type, structured_fields_json,
          verified_fields_json, is_verified, edited_by, updated_at
        ) VALUES (?, ?, ?, ?, ?, 0, ?, datetime('now'))
        ON CONFLICT(document_id) DO UPDATE SET
          raw_ocr_text = COALESCE(NULLIF(?, ''), raw_ocr_text),
          detected_doc_type = excluded.detected_doc_type,
          verified_fields_json = excluded.verified_fields_json,
          edited_by = excluded.edited_by,
          updated_at = datetime('now')`
      ).run(
        docId,
        rawOcrText || '',
        finalType,
        JSON.stringify(originalFields),
        JSON.stringify(normalizedEdited),
        req.authUser!.id,
        rawOcrText || ''
      );
    })();

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_EXTRACTION_EDITED',
      entityType: 'documents',
      entityId: docId,
      details:
        modifiedFields.length > 0
          ? `Nurse saved edits without auto-approving (${finalTitle}): ${modifiedFields.join(', ')}.`
          : `Nurse saved review draft for "${finalTitle}" (status remains ${doc.verification_status}).`,
      ipAddress: getClientIp(req),
    });

    const updatedDoc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name,
                u1.full_name as uploaded_by_name, u2.full_name as verified_by_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         LEFT JOIN users u1 ON u1.id = d.uploaded_by
         LEFT JOIN users u2 ON u2.id = d.verified_by
         WHERE d.id = ?`
      )
      .get(docId);
    const extraction = db
      .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
      .get(docId);
    const auditTrail = db
      .prepare(
        `SELECT * FROM audit_logs WHERE entity_type = 'documents' AND entity_id = ? ORDER BY id DESC LIMIT 30`
      )
      .all(String(docId));

    res.json({ document: updatedDoc, extraction, modifiedFields, auditTrail });
  }
);

app.post(
  '/api/documents/:id/reparse',
  requireAuth,
  requireRole('admin', 'nurse'),
  async (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(
        `SELECT d.*, p.full_name as patient_name, p.patient_uid
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         WHERE d.id = ?`
      )
      .get(docId) as
      | {
          id: number;
          patient_id: number;
          patient_name: string;
          patient_uid: string;
          title: string;
          document_type: DocumentType;
        }
      | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }

    const existing = db
      .prepare(`SELECT raw_ocr_text FROM extracted_document_data WHERE document_id = ?`)
      .get(docId) as { raw_ocr_text: string } | undefined;

    const { rawOcrText } = req.body as { rawOcrText?: string };
    const textToParse = (rawOcrText ?? existing?.raw_ocr_text ?? '').trim();
    if (!textToParse) {
      res.status(400).json({ error: 'No extracted OCR text available to re-parse.' });
      return;
    }

    const structured = await structureOcrWithGemini(
      textToParse,
      doc.patient_name,
      doc.document_type
    );

    db.transaction(() => {
      db.prepare(
        `INSERT INTO extracted_document_data (
          document_id, raw_ocr_text, detected_doc_type, structured_fields_json,
          verified_fields_json, is_verified, edited_by, updated_at
        ) VALUES (?, ?, ?, ?, NULL, 0, ?, datetime('now'))
        ON CONFLICT(document_id) DO UPDATE SET
          raw_ocr_text = excluded.raw_ocr_text,
          detected_doc_type = excluded.detected_doc_type,
          structured_fields_json = excluded.structured_fields_json,
          edited_by = excluded.edited_by,
          updated_at = datetime('now')`
      ).run(
        docId,
        textToParse,
        structured.detectedType,
        JSON.stringify(structured.fields),
        req.authUser!.id
      );
    })();

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_OCR_REPARSED',
      entityType: 'documents',
      entityId: docId,
      details: `Re-parsed structured medical fields from OCR text (${structured.fields.testMetrics.length} lab metrics, ${(structured.fields.medicationItems || []).length} medications).`,
      ipAddress: getClientIp(req),
    });

    const updatedDoc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name,
                u1.full_name as uploaded_by_name, u2.full_name as verified_by_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         LEFT JOIN users u1 ON u1.id = d.uploaded_by
         LEFT JOIN users u2 ON u2.id = d.verified_by
         WHERE d.id = ?`
      )
      .get(docId);
    const extraction = db
      .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
      .get(docId);
    const auditTrail = db
      .prepare(
        `SELECT * FROM audit_logs WHERE entity_type = 'documents' AND entity_id = ? ORDER BY id DESC LIMIT 30`
      )
      .all(String(docId));

    res.json({
      document: updatedDoc,
      extraction,
      auditTrail,
      usedGeminiStructuring: structured.usedGemini,
      geminiWarning: structured.geminiWarning || null,
    });
  }
);

app.post(
  '/api/documents/:id/vision-ocr',
  requireAuth,
  requireRole('admin', 'nurse'),
  async (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(`SELECT id, mime_type, storage_path FROM documents WHERE id = ?`)
      .get(docId) as { id: number; mime_type: string; storage_path: string } | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }
    const safePath = resolveSafeStoragePath(doc.storage_path);
    if (!safePath || !fs.existsSync(safePath)) {
      res.status(404).json({ error: 'Document file missing on server.' });
      return;
    }

    try {
      const fileBuffer = fs.readFileSync(safePath);
      const result = await extractDocumentWithGeminiVision(fileBuffer, doc.mime_type);
      res.json({ rawText: result.rawText });
    } catch (err: unknown) {
      const classified = classifyGeminiError(err);
      res.status(classified.httpStatus).json({
        error: classified.userMessage,
        errorCode: classified.code,
        retryable: classified.retryable,
      });
    }
  }
);

app.post(
  '/api/documents/:id/verify',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         WHERE d.id = ?`
      )
      .get(docId) as
      | {
          id: number;
          patient_id: number;
          patient_uid: string;
          patient_name: string;
          title: string;
          document_type: DocumentType;
          upload_date: string;
        }
      | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }

    const { title, documentType, verifiedFields, rawOcrText } = req.body as {
      title?: string;
      documentType?: DocumentType;
      verifiedFields?: StructuredDocumentFields;
      rawOcrText?: string;
    };

    if (!verifiedFields) {
      res.status(400).json({ error: 'Verified structured fields are required.' });
      return;
    }

    const normalizedVerified = normalizeStructuredFields(verifiedFields);
    const finalType = documentType || doc.document_type;
    const finalTitle = title?.trim() || doc.title;
    const nowIso = new Date().toISOString();

    const existingExtraction = db
      .prepare(`SELECT structured_fields_json FROM extracted_document_data WHERE document_id = ?`)
      .get(docId) as { structured_fields_json: string } | undefined;

    let originalExtracted = createEmptyStructuredFields();
    if (existingExtraction?.structured_fields_json) {
      try {
        originalExtracted = normalizeStructuredFields(
          JSON.parse(existingExtraction.structured_fields_json)
        );
      } catch {
        // keep empty
      }
    }
    const modifiedFields = existingExtraction
      ? computeModifiedFields(originalExtracted, normalizedVerified)
      : [];

    db.transaction(() => {
      db.prepare(
        `UPDATE documents
         SET title = ?, document_type = ?, processing_status = 'Verified',
             verification_status = 'Verified', verified_by = ?, verified_at = ?
         WHERE id = ?`
      ).run(finalTitle, finalType, req.authUser!.id, nowIso, docId);

      db.prepare(
        `INSERT INTO extracted_document_data (
          document_id, raw_ocr_text, detected_doc_type, structured_fields_json,
          verified_fields_json, is_verified, edited_by, verified_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, datetime('now'))
        ON CONFLICT(document_id) DO UPDATE SET
          raw_ocr_text = COALESCE(NULLIF(?, ''), raw_ocr_text),
          detected_doc_type = excluded.detected_doc_type,
          verified_fields_json = excluded.verified_fields_json,
          is_verified = 1,
          edited_by = excluded.edited_by,
          verified_at = excluded.verified_at,
          updated_at = datetime('now')`
      ).run(
        docId,
        rawOcrText || '',
        finalType,
        JSON.stringify(existingExtraction ? originalExtracted : normalizedVerified),
        JSON.stringify(normalizedVerified),
        req.authUser!.id,
        nowIso,
        rawOcrText || ''
      );

      db.prepare(
        `UPDATE notifications
         SET is_completed = 1, completed_by = ?, completed_at = datetime('now')
         WHERE document_id = ? AND alert_type IN ('awaiting_verification', 'ocr_failed') AND is_completed = 0`
      ).run(req.authUser!.id, docId);

      if (finalType === 'Laboratory Report') {
        const summaryMetrics = (normalizedVerified.testMetrics || [])
          .slice(0, 6)
          .map(
            (m) =>
              `${m.name}: ${m.value}${m.unit ? ' ' + m.unit : ''}${m.abnormalityFlag ? ` (${m.abnormalityFlag})` : ''}`
          )
          .join(', ');

        db.prepare(
          `INSERT INTO laboratory_register (
            document_id, patient_id, patient_uid, patient_name, report_type,
            lab_summary, upload_date, verification_status, verified_by_name, verified_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Verified', ?, ?)
          ON CONFLICT(document_id) DO UPDATE SET
            report_type = excluded.report_type,
            lab_summary = excluded.lab_summary,
            verification_status = 'Verified',
            verified_by_name = excluded.verified_by_name,
            verified_at = excluded.verified_at`
        ).run(
          docId,
          doc.patient_id,
          doc.patient_uid,
          doc.patient_name,
          finalTitle,
          summaryMetrics ||
            normalizedVerified.conclusionOrImpression ||
            normalizedVerified.observations ||
            normalizedVerified.diagnosisOrFindings ||
            'Verified laboratory report',
          doc.upload_date,
          req.authUser!.fullName,
          nowIso
        );
      }

      if (finalType === 'Referral Note') {
        const dest =
          normalizedVerified.referralDestination?.trim() || 'Destination Not Specified';
        const status = dest === 'Destination Not Specified' ? 'Incomplete' : 'Pending';

        db.prepare(
          `INSERT INTO referral_register (
            document_id, patient_id, patient_uid, patient_name, referral_date,
            referral_destination, reason_summary, referral_status, verified_by_name
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT(document_id) DO UPDATE SET
            referral_date = excluded.referral_date,
            referral_destination = excluded.referral_destination,
            reason_summary = excluded.reason_summary,
            referral_status = excluded.referral_status,
            verified_by_name = excluded.verified_by_name`
        ).run(
          docId,
          doc.patient_id,
          doc.patient_uid,
          doc.patient_name,
          normalizedVerified.documentDate || doc.upload_date,
          dest,
          normalizedVerified.referralReason ||
            normalizedVerified.diagnosisOrFindings ||
            normalizedVerified.clinicalHistory ||
            normalizedVerified.notes ||
            finalTitle,
          status,
          req.authUser!.fullName
        );

        if (status === 'Incomplete') {
          db.prepare(
            `INSERT INTO notifications (
              alert_type, title, message, patient_id, document_id, severity
            ) VALUES ('incomplete_referral', ?, ?, ?, ?, 'warning')`
          ).run(
            'Incomplete Referral Destination',
            `Verified referral note for ${doc.patient_name} (${doc.patient_uid}) is missing a referral destination facility.`,
            doc.patient_id,
            docId
          );
        }
      }
    })();

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_VERIFIED',
      entityType: 'documents',
      entityId: docId,
      details: `Approved and verified "${finalTitle}" (${finalType}) for ${doc.patient_uid}.${modifiedFields.length > 0 ? ` Nurse-edited fields: ${modifiedFields.join(', ')}.` : ' Confirmed extracted values without changes.'}`,
      ipAddress: getClientIp(req),
    });

    const updatedDoc = db
      .prepare(
        `SELECT d.*, p.patient_uid, p.full_name as patient_name,
                u1.full_name as uploaded_by_name, u2.full_name as verified_by_name
         FROM documents d
         JOIN patients p ON p.id = d.patient_id
         LEFT JOIN users u1 ON u1.id = d.uploaded_by
         LEFT JOIN users u2 ON u2.id = d.verified_by
         WHERE d.id = ?`
      )
      .get(docId);
    const extraction = db
      .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
      .get(docId);
    const auditTrail = db
      .prepare(
        `SELECT * FROM audit_logs WHERE entity_type = 'documents' AND entity_id = ? ORDER BY id DESC LIMIT 30`
      )
      .all(String(docId));

    res.json({ document: updatedDoc, extraction, auditTrail });
  }
);

app.delete(
  '/api/documents/:id',
  requireAuth,
  requireRole('admin', 'nurse'),
  (req: AuthenticatedRequest, res) => {
    const docId = Number(req.params.id);
    const doc = db
      .prepare(`SELECT id, title, storage_path FROM documents WHERE id = ?`)
      .get(docId) as { id: number; title: string; storage_path: string } | undefined;

    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }

    db.prepare(`DELETE FROM documents WHERE id = ?`).run(docId);
    const safePath = resolveSafeStoragePath(doc.storage_path);
    if (safePath && fs.existsSync(safePath)) {
      try {
        fs.unlinkSync(safePath);
      } catch {
        // ignore
      }
    }

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'DOCUMENT_DELETED',
      entityType: 'documents',
      entityId: docId,
      details: `Deleted document "${doc.title}".`,
      ipAddress: getClientIp(req),
    });

    res.json({ success: true });
  }
);

function normalizeSimplifierLanguage(input: unknown): 'en' | 'kn' {
  if (typeof input !== 'string') return 'en';
  const normalized = input.trim().toLowerCase();
  if (normalized === 'kn' || normalized === 'kannada' || normalized === 'ಕನ್ನಡ') {
    return 'kn';
  }
  return 'en';
}

// ---------- AI Medical Report Simplifier ----------
app.post('/api/reports/simplify', requireAuth, async (req: AuthenticatedRequest, res) => {
  const { documentId, language } = req.body as {
    documentId?: number;
    language?: string;
  };

  const lang: 'en' | 'kn' = normalizeSimplifierLanguage(language);
  const docId = Number(documentId);

  const doc = db
    .prepare(`SELECT id, patient_id, title, document_type FROM documents WHERE id = ?`)
    .get(docId) as
    | { id: number; patient_id: number; title: string; document_type: DocumentType }
    | undefined;

  if (!doc) {
    res.status(404).json({ error: 'Selected medical document was not found.' });
    return;
  }

  const extraction = db
    .prepare(`SELECT * FROM extracted_document_data WHERE document_id = ?`)
    .get(docId) as
    | {
        raw_ocr_text: string;
        structured_fields_json: string;
        verified_fields_json: string | null;
      }
    | undefined;

  let fields: StructuredDocumentFields = createEmptyStructuredFields();

  if (extraction) {
    try {
      const jsonStr = extraction.verified_fields_json || extraction.structured_fields_json;
      fields = normalizeStructuredFields(JSON.parse(jsonStr));
    } catch {
      // keep default empty fields
    }
  }

  const result = await simplifyReportWithGemini({
    documentTitle: doc.title,
    documentType: doc.document_type,
    rawText: extraction?.raw_ocr_text || doc.title,
    fields,
    language: lang,
  });

  let savedSummaryId: number | null = null;
  if (result.aiAvailable && result.summary) {
    const info = db
      .prepare(
        `INSERT INTO report_summaries (
          document_id, patient_id, language, source_mode, overview,
          medical_terms_json, abbreviations_json, value_explanations_json,
          important_observations_json, conclusion_or_impression,
          questions_for_doctor_json, disclaimer, generated_by
        ) VALUES (?, ?, ?, 'gemini', ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        doc.id,
        doc.patient_id,
        lang,
        result.summary.overview,
        JSON.stringify(result.summary.medicalTerms),
        JSON.stringify(result.summary.abbreviations),
        JSON.stringify(result.summary.valueExplanations),
        JSON.stringify(result.summary.observationsAndFindings || []),
        (result.summary.importantDetails || []).join('\n'),
        JSON.stringify(result.summary.questionsForDoctor),
        result.summary.disclaimer,
        req.authUser!.id
      );
    savedSummaryId = Number(info.lastInsertRowid);
  }

  logAudit({
    userId: req.authUser!.id,
    userEmail: req.authUser!.email,
    userRole: req.authUser!.role,
    action: result.aiAvailable ? 'REPORT_SIMPLIFIED' : 'REPORT_SIMPLIFY_UNAVAILABLE',
    entityType: 'documents',
    entityId: doc.id,
    details: result.aiAvailable
      ? `Generated ${lang.toUpperCase()} Gemini AI explanation for "${doc.title}".`
      : `Gemini AI unavailable (${result.errorCode || 'ERROR'}) when simplifying "${doc.title}".`,
    ipAddress: getClientIp(req),
  });

  res.json({
    aiAvailable: result.aiAvailable,
    errorCode: result.errorCode || null,
    errorStatus: result.errorStatus || null,
    error: result.error || null,
    summary: result.summary,
    glossaryReference: result.glossaryReference,
    savedSummaryId,
    language: lang,
  });
});

app.get('/api/reports/summaries', requireAuth, (req, res) => {
  const patientId = req.query.patientId ? Number(req.query.patientId) : null;
  const documentId = req.query.documentId ? Number(req.query.documentId) : null;

  let sql = `
    SELECT rs.*, d.title as document_title, d.document_type, p.patient_uid, p.full_name as patient_name
    FROM report_summaries rs
    JOIN documents d ON d.id = rs.document_id
    JOIN patients p ON p.id = rs.patient_id
    WHERE 1=1
  `;
  const params: unknown[] = [];
  if (patientId) {
    sql += ` AND rs.patient_id = ?`;
    params.push(patientId);
  }
  if (documentId) {
    sql += ` AND rs.document_id = ?`;
    params.push(documentId);
  }
  sql += ` ORDER BY rs.id DESC LIMIT 30`;

  const summaries = db.prepare(sql).all(...params);
  res.json({ summaries });
});

// ---------- Digital Registers (Verified Data Only) ----------
app.get('/api/registers', requireAuth, (req, res) => {
  const search = String(req.query.q ?? '').trim();
  const dateFilter = String(req.query.date ?? '').trim();
  const patientUidFilter = String(req.query.patientUid ?? '').trim();

  const like = `%${search}%`;

  let pSql = `SELECT * FROM patient_register WHERE 1=1`;
  const pParams: unknown[] = [];
  if (search) {
    pSql += ` AND (patient_uid LIKE ? OR patient_name LIKE ? OR phone LIKE ?)`;
    pParams.push(like, like, like);
  }
  if (dateFilter) {
    pSql += ` AND registration_date = ?`;
    pParams.push(dateFilter);
  }
  if (patientUidFilter) {
    pSql += ` AND patient_uid LIKE ?`;
    pParams.push(`%${patientUidFilter}%`);
  }
  pSql += ` ORDER BY registration_date DESC, id DESC`;
  const patientRegister = db.prepare(pSql).all(...pParams);

  let vSql = `
    SELECT v.id, v.patient_id, p.patient_uid, p.full_name as patient_name,
           v.visit_date, v.visit_type, v.chief_complaint, v.visit_details, v.assigned_staff_name
    FROM visits v
    JOIN patients p ON p.id = v.patient_id
    WHERE p.is_archived = 0
  `;
  const vParams: unknown[] = [];
  if (search) {
    vSql += ` AND (p.patient_uid LIKE ? OR p.full_name LIKE ? OR v.visit_details LIKE ?)`;
    vParams.push(like, like, like);
  }
  if (dateFilter) {
    vSql += ` AND v.visit_date = ?`;
    vParams.push(dateFilter);
  }
  if (patientUidFilter) {
    vSql += ` AND p.patient_uid LIKE ?`;
    vParams.push(`%${patientUidFilter}%`);
  }
  vSql += ` ORDER BY v.visit_date DESC, v.id DESC`;
  const dailyVisitRegister = db.prepare(vSql).all(...vParams);

  let lSql = `SELECT * FROM laboratory_register WHERE verification_status = 'Verified'`;
  const lParams: unknown[] = [];
  if (search) {
    lSql += ` AND (patient_uid LIKE ? OR patient_name LIKE ? OR report_type LIKE ?)`;
    lParams.push(like, like, like);
  }
  if (dateFilter) {
    lSql += ` AND upload_date = ?`;
    lParams.push(dateFilter);
  }
  if (patientUidFilter) {
    lSql += ` AND patient_uid LIKE ?`;
    lParams.push(`%${patientUidFilter}%`);
  }
  lSql += ` ORDER BY upload_date DESC, id DESC`;
  const laboratoryRegister = db.prepare(lSql).all(...lParams);

  let rSql = `SELECT * FROM referral_register WHERE 1=1`;
  const rParams: unknown[] = [];
  if (search) {
    rSql += ` AND (patient_uid LIKE ? OR patient_name LIKE ? OR referral_destination LIKE ?)`;
    rParams.push(like, like, like);
  }
  if (dateFilter) {
    rSql += ` AND referral_date = ?`;
    rParams.push(dateFilter);
  }
  if (patientUidFilter) {
    rSql += ` AND patient_uid LIKE ?`;
    rParams.push(`%${patientUidFilter}%`);
  }
  rSql += ` ORDER BY referral_date DESC, id DESC`;
  const referralRegister = db.prepare(rSql).all(...rParams);

  res.json({
    patientRegister,
    dailyVisitRegister,
    laboratoryRegister,
    referralRegister,
  });
});

app.patch(
  '/api/registers/referral/:id',
  requireAuth,
  requireRole('admin', 'nurse', 'doctor'),
  (req: AuthenticatedRequest, res) => {
    const id = Number(req.params.id);
    const { referral_status, referral_destination } = req.body as {
      referral_status?: 'Pending' | 'Completed' | 'Follow-up Required' | 'Incomplete';
      referral_destination?: string;
    };

    const info = db
      .prepare(
        `UPDATE referral_register
         SET referral_status = COALESCE(?, referral_status),
             referral_destination = COALESCE(NULLIF(?, ''), referral_destination)
         WHERE id = ?`
      )
      .run(referral_status || null, referral_destination || '', id);

    if (info.changes === 0) {
      res.status(404).json({ error: 'Referral register entry not found.' });
      return;
    }

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'REFERRAL_STATUS_UPDATED',
      entityType: 'referral_register',
      entityId: id,
      details: `Updated referral status to ${referral_status || 'modified'}.`,
      ipAddress: getClientIp(req),
    });

    res.json({ success: true });
  }
);

// ---------- Alerts & Notifications ----------
app.get('/api/notifications', requireAuth, (req, res) => {
  const showCompleted = req.query.completed === '1';
  const rows = db
    .prepare(
      `SELECT n.*, p.patient_uid, p.full_name as patient_name, d.title as document_title
       FROM notifications n
       LEFT JOIN patients p ON p.id = n.patient_id
       LEFT JOIN documents d ON d.id = n.document_id
       ${showCompleted ? '' : 'WHERE n.is_completed = 0'}
       ORDER BY n.is_completed ASC, n.id DESC`
    )
    .all();

  const openCount = (
    db.prepare(`SELECT COUNT(*) as c FROM notifications WHERE is_completed = 0`).get() as {
      c: number;
    }
  ).c;

  res.json({ notifications: rows, openCount });
});

app.patch('/api/notifications/:id/complete', requireAuth, (req: AuthenticatedRequest, res) => {
  const id = Number(req.params.id);
  const info = db
    .prepare(
      `UPDATE notifications
       SET is_completed = 1, completed_by = ?, completed_at = datetime('now')
       WHERE id = ?`
    )
    .run(req.authUser!.id, id);

  if (info.changes === 0) {
    res.status(404).json({ error: 'Alert not found.' });
    return;
  }

  res.json({ success: true });
});

// ---------- Staff Management & Audit Logs (Admin Only) ----------
app.get('/api/staff', requireAuth, requireRole('admin'), (_req, res) => {
  const staff = db
    .prepare(
      `SELECT id, employee_id, full_name, username, email, role, designation,
              department, phone, joining_date, status, is_active, created_at
       FROM users ORDER BY id ASC`
    )
    .all();
  res.json({ staff });
});

app.post(
  '/api/staff',
  requireAuth,
  requireRole('admin'),
  (req: AuthenticatedRequest, res) => {
    const {
      full_name,
      phone,
      email,
      username,
      password,
      confirmPassword,
      role,
      designation,
      department,
      joining_date,
    } = req.body as {
      full_name?: string;
      phone?: string;
      email?: string;
      username?: string;
      password?: string;
      confirmPassword?: string;
      role?: UserRole;
      designation?: string;
      department?: string;
      joining_date?: string;
    };

    if (
      !full_name?.trim() ||
      !phone?.trim() ||
      !email?.trim() ||
      !username?.trim() ||
      !password ||
      password.length < 6
    ) {
      res.status(400).json({
        error:
          'Full name, phone number, email, username, and password (minimum 6 characters) are required.',
      });
      return;
    }

    if (confirmPassword !== undefined && password !== confirmPassword) {
      res.status(400).json({
        error: 'Password and confirm password do not match.',
      });
      return;
    }

    const assignedRole: UserRole =
      role && VALID_ROLES.includes(role) ? role : 'nurse';
    const normalizedEmail = email.trim().toLowerCase();
    const normalizedUsername = username.trim().replace(/\s+/g, '').toLowerCase();
    if (normalizedUsername.length < 3) {
      res.status(400).json({ error: 'Username must be at least 3 characters.' });
      return;
    }

    const existingEmail = db
      .prepare(`SELECT id FROM users WHERE LOWER(email) = ?`)
      .get(normalizedEmail);
    if (existingEmail) {
      res.status(409).json({ error: 'A staff account with this email address already exists.' });
      return;
    }

    const existingUsername = db
      .prepare(`SELECT id FROM users WHERE LOWER(username) = ?`)
      .get(normalizedUsername);
    if (existingUsername) {
      res.status(409).json({ error: 'This username is already taken. Please choose another.' });
      return;
    }

    const employeeId = generateEmployeeId();
    const recoveryKey = generateRecoveryKey();
    const recoveryHash = hashRecoveryKey(recoveryKey);
    const defaultDesignation =
      assignedRole === 'admin'
        ? 'Administrator'
        : assignedRole === 'doctor'
          ? 'Medical Officer'
          : assignedRole === 'nurse'
            ? 'Staff Nurse'
            : 'Healthcare Staff';

    try {
      const info = db
        .prepare(
          `INSERT INTO users (
            employee_id, full_name, username, email, password_hash, role,
            designation, department, phone, joining_date, status, is_active, recovery_code_hash
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Active', 1, ?)`
        )
        .run(
          employeeId,
          full_name.trim(),
          normalizedUsername,
          normalizedEmail,
          hashPassword(password),
          assignedRole,
          (designation || defaultDesignation).trim(),
          (department || 'General Outpatient').trim(),
          phone.trim(),
          joining_date?.trim() || new Date().toISOString().slice(0, 10),
          recoveryHash
        );

      const created = db
        .prepare(
          `SELECT id, employee_id, full_name, username, email, role, designation,
                  department, phone, joining_date, status, is_active, created_at
           FROM users WHERE id = ?`
        )
        .get(Number(info.lastInsertRowid));

      logAudit({
        userId: req.authUser!.id,
        userEmail: req.authUser!.email,
        userRole: req.authUser!.role,
        action: 'STAFF_CREATED',
        entityType: 'users',
        entityId: Number(info.lastInsertRowid),
        details: `Added ${assignedRole} "${full_name.trim()}" (${employeeId}, username: ${normalizedUsername}).`,
        ipAddress: getClientIp(req),
      });

      res.status(201).json({
        message: 'Account Created Successfully',
        staffMember: created,
        recoveryKey,
      });
    } catch {
      res.status(409).json({
        error: 'A staff account with this email or username already exists.',
      });
    }
  }
);

app.patch(
  '/api/staff/:id',
  requireAuth,
  requireRole('admin'),
  (req: AuthenticatedRequest, res) => {
    const targetId = Number(req.params.id);
    const {
      full_name,
      phone,
      email,
      username,
      role,
      designation,
      department,
      joining_date,
      is_active,
      status,
    } = req.body as {
      full_name?: string;
      phone?: string;
      email?: string;
      username?: string;
      role?: UserRole;
      designation?: string;
      department?: string;
      joining_date?: string;
      is_active?: number;
      status?: 'Active' | 'Inactive';
    };

    const nextIsActive =
      is_active !== undefined
        ? is_active
        : status !== undefined
          ? status === 'Active'
            ? 1
            : 0
          : null;
    const nextStatus =
      nextIsActive !== null ? (nextIsActive === 1 ? 'Active' : 'Inactive') : null;

    if (targetId === req.authUser!.id && nextIsActive === 0) {
      res.status(400).json({
        error: 'You cannot deactivate your own active administrator account.',
      });
      return;
    }

    const assignedRole =
      role && VALID_ROLES.includes(role) ? role : null;

    try {
      const info = db
        .prepare(
          `UPDATE users
           SET full_name = COALESCE(NULLIF(?, ''), full_name),
               phone = COALESCE(?, phone),
               email = COALESCE(NULLIF(?, ''), email),
               username = COALESCE(NULLIF(?, ''), username),
               role = COALESCE(?, role),
               designation = COALESCE(NULLIF(?, ''), designation),
               department = COALESCE(NULLIF(?, ''), department),
               joining_date = COALESCE(NULLIF(?, ''), joining_date),
               is_active = COALESCE(?, is_active),
               status = COALESCE(?, status),
               updated_at = datetime('now')
           WHERE id = ?`
        )
        .run(
          full_name?.trim() || '',
          phone !== undefined ? phone.trim() : null,
          email?.trim().toLowerCase() || '',
          username?.trim().replace(/\s+/g, '').toLowerCase() || '',
          assignedRole,
          designation?.trim() || '',
          department?.trim() || '',
          joining_date?.trim() || '',
          nextIsActive,
          nextStatus,
          targetId
        );

      if (info.changes === 0) {
        res.status(404).json({ error: 'Staff member not found.' });
        return;
      }

      if (nextIsActive === 0) {
        revokeAllUserSessions(targetId);
      }

      const updated = db
        .prepare(
          `SELECT id, employee_id, full_name, username, email, role, designation,
                  department, phone, joining_date, status, is_active, created_at
           FROM users WHERE id = ?`
        )
        .get(targetId);

      logAudit({
        userId: req.authUser!.id,
        userEmail: req.authUser!.email,
        userRole: req.authUser!.role,
        action: 'STAFF_UPDATED',
        entityType: 'users',
        entityId: targetId,
        details: `Updated staff account #${targetId}.`,
        ipAddress: getClientIp(req),
      });

      res.json({ success: true, staffMember: updated });
    } catch {
      res.status(409).json({
        error: 'Another staff account already uses that email or username.',
      });
    }
  }
);

app.post(
  '/api/staff/:id/reset-password',
  requireAuth,
  requireRole('admin'),
  (req: AuthenticatedRequest, res) => {
    const targetId = Number(req.params.id);
    const { newPassword, confirmPassword } = req.body as {
      newPassword?: string;
      confirmPassword?: string;
    };

    if (!newPassword || newPassword.length < 6) {
      res.status(400).json({ error: 'New password must be at least 6 characters.' });
      return;
    }

    if (confirmPassword !== undefined && newPassword !== confirmPassword) {
      res.status(400).json({ error: 'New password and confirm password do not match.' });
      return;
    }

    const target = db
      .prepare(`SELECT id, employee_id, full_name FROM users WHERE id = ?`)
      .get(targetId) as { id: number; employee_id: string; full_name: string } | undefined;

    if (!target) {
      res.status(404).json({ error: 'Staff member not found.' });
      return;
    }

    db.prepare(`UPDATE users SET password_hash = ?, updated_at = datetime('now') WHERE id = ?`).run(
      hashPassword(newPassword),
      targetId
    );
    revokeAllUserSessions(targetId);

    logAudit({
      userId: req.authUser!.id,
      userEmail: req.authUser!.email,
      userRole: req.authUser!.role,
      action: 'STAFF_PASSWORD_RESET',
      entityType: 'users',
      entityId: targetId,
      details: `Administrator reset password for ${target.full_name} (${target.employee_id}).`,
      ipAddress: getClientIp(req),
    });

    res.json({ success: true });
  }
);

app.get('/api/audit-logs', requireAuth, requireRole('admin'), (_req, res) => {
  const logs = db
    .prepare(`SELECT * FROM audit_logs ORDER BY id DESC LIMIT 100`)
    .all();
  res.json({ logs });
});

// ---------- Server Startup with Vite / Static Fallback ----------
async function startServer(): Promise<void> {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
  console.log(`PHC SmartCare server listening on http://localhost:${PORT}`);
});
}

startServer().catch((err) => {
  console.error('Failed to start PHC SmartCare server:', err);
  process.exit(1);
});
