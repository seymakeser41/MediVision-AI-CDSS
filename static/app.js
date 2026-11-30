/**
 * MediVision AI - Frontend Uygulama Mantığı
 * Klinik Karar Destek Sistemi (CDSS) & Çoklu Model Şeffaflık Arayüzü
 */

document.addEventListener("DOMContentLoaded", () => {
    // ==========================================
    // 1. MODEL TANIMLARI VE BİLGİ KARTLARI KONFİGÜRASYONU
    // ==========================================
    // Model listesi sunucudan (/api/benchmark-results) yüklenir; kaynak: model_kayitlari.json
    let MODEL_CONFIGS = {};

    // ==========================================
    // 2. STATE VE DEĞİŞKENLER
    // ==========================================
    const state = {
        selectedModel: null, // model_kayitlari.json id'si
        benchmark: null,
        reportLang: (() => { try { return localStorage.getItem("medivision_report_lang") === "en" ? "en" : "tr"; } catch (e) { return "tr"; } })(),
        editorAutoText: "", // düzenleme alanına otomatik konan son metin (hekim değiştirdiyse dil değişiminde korunur)
        currentMode: "split", // split | overlay | cleaned | raw
        activeCaseId: null,
        isAnalyzing: false,
        analysisData: null,
        sliderPosition: 50, // %
        maskOpacity: 0.85,
        showContour: true,
        theme: "dark",
        activeDatasetSplit: "train",
        datasetCache: { train: null, val: null, test: null },
        datasetFilterQuery: "",
        currentUser: null,
        authToken: null // Oturum artık HttpOnly çerezde tutulur; JS token'a erişmez
    };

    // Eski sürümlerden kalan token'ı tarayıcı deposundan temizle
    try { localStorage.removeItem("medivision_token"); } catch (e) {}

    // Oturum süresi dolarsa / sunucu 401 dönerse giriş panelini aç
    const _nativeFetch = window.fetch.bind(window);
    window.fetch = async (input, init = {}) => {
        const res = await _nativeFetch(input, { credentials: "same-origin", ...init });
        const url = typeof input === "string" ? input : (input && input.url) || "";
        if (res.status === 401 && url.includes("/api/") && !url.includes("/api/auth/")) {
            state.currentUser = null;
            updateUserUI(null);
            openAuthModal(false);
        }
        return res;
    };

    // DOM Elementleri
    const elements = {
        // Model Seçim Menüsü ve Bilgi Kartı
        modelSelectDropdown: document.getElementById("modelSelectDropdown"),
        modelInfoCard: document.getElementById("modelInfoCard"),
        micBadge: document.getElementById("micBadge"),
        micTag: document.getElementById("micTag"),
        micTitle: document.getElementById("micTitle"),
        micDesc: document.getElementById("micDesc"),
        micPillsRow: document.getElementById("micPillsRow"),

        // Sekmeler
        tabFeatured: document.getElementById("tabFeatured"),
        tabUpload: document.getElementById("tabUpload"),
        tabDataset: document.getElementById("tabDataset"),
        featuredView: document.getElementById("featuredView"),
        uploadView: document.getElementById("uploadView"),
        datasetView: document.getElementById("datasetView"),
        featuredGrid: document.getElementById("featuredGrid"),
        datasetList: document.getElementById("datasetList"),
        datasetSearchInput: document.getElementById("datasetSearchInput"),
        btnRandomSample: document.getElementById("btnRandomSample"),

        // Dropzone & Dosya Yükleme
        dropzone: document.getElementById("dropzone"),
        fileInput: document.getElementById("fileInput"),
        btnBrowseFile: document.getElementById("btnBrowseFile"),

        // Görüntü Sahnesi & Modlar
        imageStage: document.getElementById("imageStage"),
        stagePlaceholder: document.getElementById("stagePlaceholder"),
        stageLoading: document.getElementById("stageLoading"),
        loadingStageTitle: document.getElementById("loadingStageTitle"),
        loadingStageDesc: document.getElementById("loadingStageDesc"),
        activeCaseTag: document.getElementById("activeCaseTag"),
        
        // Slider Elementleri
        splitSliderContainer: document.getElementById("splitSliderContainer"),
        splitImgBefore: document.getElementById("splitImgBefore"),
        splitImgAfter: document.getElementById("splitImgAfter"),
        splitAfterWrapper: document.getElementById("splitAfterWrapper"),
        sliderHandle: document.getElementById("sliderHandle"),
        
        // Tekli Görünüm
        singleImgContainer: document.getElementById("singleImgContainer"),
        singleStageImg: document.getElementById("singleStageImg"),

        // Statik YOLO Dice Skoru Etiketi
        yoloDiceBadgeCard: document.getElementById("yoloDiceBadgeCard"),

        // Mod Düğmeleri & Kontroller
        modeButtons: document.querySelectorAll(".mode-btn"),
        maskOpacitySlider: document.getElementById("maskOpacitySlider"),
        maskOpacityVal: document.getElementById("maskOpacityVal"),
        btnToggleContour: document.getElementById("btnToggleContour"),
        btnResetZoom: document.getElementById("btnResetZoom"),
        btnFullscreen: document.getElementById("btnFullscreen"),

        // Segmentasyon Metrikleri
        valDetectionCount: document.getElementById("valDetectionCount"),
        valYoloConf: document.getElementById("valYoloConf"),
        valAreaRatio: document.getElementById("valAreaRatio"),
        valYoloTime: document.getElementById("valYoloTime"),

        // CDSS Triyaj & Risk
        cdssTriageCard: document.getElementById("cdssTriageCard"),
        triageBadge: document.getElementById("triageBadge"),
        triageSummary: document.getElementById("triageSummary"),
        clinicalTagsContainer: document.getElementById("clinicalTagsContainer"),
        triageIconWrap: document.getElementById("triageIconWrap"),

        // Rapor Sekmeleri
        rtabButtons: document.querySelectorAll(".rtab-btn"),
        reportPanes: document.querySelectorAll(".report-tab-pane"),
        tabGroundTruthBtn: document.getElementById("tabGroundTruthBtn"),
        badgeGtAvailable: document.getElementById("badgeGtAvailable"),

        // VLM Rapor Alanları
        reportSecExam: document.getElementById("reportSecExam"),
        reportSecInd: document.getElementById("reportSecInd"),
        reportSecFind: document.getElementById("reportSecFind"),
        reportSecImp: document.getElementById("reportSecImp"),
        rawTokenBox: document.getElementById("rawTokenBox"),
        cdssAdviceText: document.getElementById("cdssAdviceText"),
        btnCopyReport: document.getElementById("btnCopyReport"),
        btnTransferToEditor: document.getElementById("btnTransferToEditor"),

        // Akademik Karşılaştırma & NLP
        valBleu1: document.getElementById("valBleu1"),
        valBleu4: document.getElementById("valBleu4"),
        valRouge1: document.getElementById("valRouge1"),
        valRougeL: document.getElementById("valRougeL"),
        gtReportText: document.getElementById("gtReportText"),
        gtPredText: document.getElementById("gtPredText"),

        // Doktor Çalışma Alanı
        doctorEditorText: document.getElementById("doctorEditorText"),
        icd10Chips: document.getElementById("icd10Chips"),
        inputDocName: document.getElementById("inputDocName"),
        inputHospital: document.getElementById("inputHospital"),
        chkDoctorApproved: document.getElementById("chkDoctorApproved"),
        btnPrintReport: document.getElementById("btnPrintReport"),

        // Navbar & Modallar
        statusLabel: document.getElementById("statusLabel"),
        btnThemeToggle: document.getElementById("btnThemeToggle"),
        themeIcon: document.getElementById("themeIcon"),
        btnQuickGuide: document.getElementById("btnQuickGuide"),
        infoModal: document.getElementById("infoModal"),
        infoModalBody: document.getElementById("infoModalBody"),
        xaiCanvas: document.getElementById("xaiCanvas"),
        xaiTokens: document.getElementById("xaiTokens"),
        xaiStats: document.getElementById("xaiStats"),
        xaiAciklama: document.getElementById("xaiAciklama"),
        btnXaiTumu: document.getElementById("btnXaiTumu"),
        chkXaiOverlay: document.getElementById("chkXaiOverlay"),
        selXaiYontem: document.getElementById("selXaiYontem"),
        btnCloseModal: document.getElementById("btnCloseModal"),

        // Model Kıyaslama & Metrik Modalı
        btnOpenBenchmarkModal: document.getElementById("btnOpenBenchmarkModal"),
        btnStripBenchmark: document.getElementById("btnStripBenchmark"),
        benchmarkModal: document.getElementById("benchmarkModal"),
        btnCloseBenchmarkModal: document.getElementById("btnCloseBenchmarkModal"),
        bTabButtons: document.querySelectorAll(".b-tab-btn"),
        bTabPanes: document.querySelectorAll(".b-tab-pane"),

        // Deney Günlüğü Elementleri
        experimentsTimeline: document.getElementById("experimentsTimeline"),
        expTotalCount: document.getElementById("expTotalCount"),
        btnOpenAddExpModal: document.getElementById("btnOpenAddExpModal"),
        addExperimentModal: document.getElementById("addExperimentModal"),
        btnCloseAddExpModal: document.getElementById("btnCloseAddExpModal"),
        btnCancelAddExp: document.getElementById("btnCancelAddExp"),
        addExperimentForm: document.getElementById("addExperimentForm"),

        // Veri Seti Kayıtları Modalı
        btnDatasetRecords: document.getElementById("btnDatasetRecords"),
        datasetModal: document.getElementById("datasetModal"),
        btnCloseDatasetModal: document.getElementById("btnCloseDatasetModal"),
        badgeTrainCount: document.getElementById("badgeTrainCount"),
        badgeValCount: document.getElementById("badgeValCount"),
        badgeTestCount: document.getElementById("badgeTestCount"),
        datasetFilterInput: document.getElementById("datasetFilterInput"),
        currentSplitLabel: document.getElementById("currentSplitLabel"),
        btnDownloadDatasetTxt: document.getElementById("btnDownloadDatasetTxt"),
        datasetScrollContainer: document.getElementById("datasetScrollContainer"),
        datasetLoadingState: document.getElementById("datasetLoadingState"),
        datasetFilesWrapper: document.getElementById("datasetFilesWrapper"),
        datasetTableBody: document.getElementById("datasetTableBody"),
        datasetFooterStatus: document.getElementById("datasetFooterStatus"),
        dsTabButtons: document.querySelectorAll(".ds-tab-btn"),

        // Printable Alanlar
        printableReportArea: document.getElementById("printableReportArea"),
        printReportNo: document.getElementById("printReportNo"),
        printDate: document.getElementById("printDate"),
        printCaseId: document.getElementById("printCaseId"),
        printPatientId: document.getElementById("printPatientId"),
        printTriageLevel: document.getElementById("printTriageLevel"),
        printImgOrig: document.getElementById("printImgOrig"),
        printImgSeg: document.getElementById("printImgSeg"),
        printReportText: document.getElementById("printReportText"),
        printSegConf: document.getElementById("printSegConf"),
        printAreaRatio: document.getElementById("printAreaRatio"),
        printIcd10: document.getElementById("printIcd10"),
        printDoctorName: document.getElementById("printDoctorName"),

        // Auth ve Kullanıcı Profili Elementleri
        doctorBadgeBtn: document.getElementById("doctorBadgeBtn"),
        docAvatar: document.getElementById("docAvatar"),
        docName: document.getElementById("docName"),
        docRole: document.getElementById("docRole"),
        badgeChevron: document.getElementById("badgeChevron"),

        authModal: document.getElementById("authModal"),
        btnCloseAuthModal: document.getElementById("btnCloseAuthModal"),
        tabAuthLoginBtn: document.getElementById("tabAuthLoginBtn"),
        tabAuthRegisterBtn: document.getElementById("tabAuthRegisterBtn"),
        authLoginView: document.getElementById("authLoginView"),
        authRegisterView: document.getElementById("authRegisterView"),

        formAuthLogin: document.getElementById("formAuthLogin"),
        loginUsername: document.getElementById("loginUsername"),
        loginPassword: document.getElementById("loginPassword"),
        btnToggleLoginPwd: document.getElementById("btnToggleLoginPwd"),
        iconEyeLogin: document.getElementById("iconEyeLogin"),
        loginAlertBox: document.getElementById("loginAlertBox"),
        btnLoginSubmit: document.getElementById("btnLoginSubmit"),
        chkRememberMe: document.getElementById("chkRememberMe"),


        formAuthRegister: document.getElementById("formAuthRegister"),
        regUsername: document.getElementById("regUsername"),
        regPassword: document.getElementById("regPassword"),
        regPasswordConfirm: document.getElementById("regPasswordConfirm"),
        registerAlertBox: document.getElementById("registerAlertBox"),
        btnRegisterSubmit: document.getElementById("btnRegisterSubmit"),

        userProfilePopover: document.getElementById("userProfilePopover"),
        uppAvatar: document.getElementById("uppAvatar"),
        uppFullName: document.getElementById("uppFullName"),
        uppRole: document.getElementById("uppRole"),
        uppEmail: document.getElementById("uppEmail"),
        btnHeaderLogout: document.getElementById("btnHeaderLogout"),

        // Ön bölütleme durumu ve dinamik kıyaslama paneli
        noSegNotice: document.getElementById("noSegNotice"),
        noSegNoticeText: document.getElementById("noSegNoticeText"),
        segMetricsGrid: document.getElementById("segMetricsGrid"),
        benchKpiGrid: document.getElementById("benchKpiGrid"),
        benchSegTable: document.getElementById("benchSegTable"),
        benchReportTable: document.getElementById("benchReportTable"),
        benchNote: document.getElementById("benchNote"),
        benchAblationGrid: document.getElementById("benchAblationGrid"),
        benchChartArea: document.getElementById("benchChartArea"),
        benchFooterText: document.getElementById("benchFooterText"),
        benchFooterBadge: document.getElementById("benchFooterBadge"),

        // Rapor dili
        reportLangToggle: document.getElementById("reportLangToggle"),
        mtNotice: document.getElementById("mtNotice"),
        mtNoticeText: document.getElementById("mtNoticeText"),
        printModelName: document.getElementById("printModelName"),
        gtLangNote: document.getElementById("gtLangNote")
    };

    // ==========================================
    // 3. BAŞLANGIÇ YÜKLEMESİ
    // (initSystem() dosyanın sonunda çağrılır: aşağıdaki const sabitleri o zamana kadar tanımlanmış olur)
    // ==========================================
    async function initSystem() {
        setupEventListeners();
        setupSplitSlider();
        applyReportLanguage();
        setupAuthSystem();
        const isAuthenticated = await checkAuthStatus();
        if (isAuthenticated) {
            await loadProtectedData();
        } else {
            openAuthModal(false);
        }
    }

    // Sunucudaki tüm veriler oturum gerektirir; yalnızca giriş yapıldıktan sonra yüklenir
    async function loadProtectedData() {
        await checkSystemStatus();
        await loadModelRegistry();
        if (!state.analysisData) {
            await loadSampleCases();
        }
        loadDatasetSummary(); // Arka planda sayıları çek
        loadExperimentsLog(); // Deney günlüğünü çek
    }

    // ==========================================
    // 3.1 KİMLİK DOĞRULAMA (AUTH) FONKSİYONLARI
    // ==========================================
    function setupAuthSystem() {
        // Sekme Değişimi: Giriş Yap / Kayıt Ol
        if (elements.tabAuthLoginBtn) {
            elements.tabAuthLoginBtn.addEventListener("click", () => {
                elements.tabAuthLoginBtn.classList.add("active");
                elements.tabAuthRegisterBtn.classList.remove("active");
                elements.authLoginView.style.display = "block";
                elements.authRegisterView.style.display = "none";
                clearAuthAlerts();
            });
        }

        if (elements.tabAuthRegisterBtn) {
            elements.tabAuthRegisterBtn.addEventListener("click", () => {
                elements.tabAuthRegisterBtn.classList.add("active");
                elements.tabAuthLoginBtn.classList.remove("active");
                elements.authRegisterView.style.display = "block";
                elements.authLoginView.style.display = "none";
                clearAuthAlerts();
            });
        }

        // Parola Göster / Gizle
        if (elements.btnToggleLoginPwd) {
            elements.btnToggleLoginPwd.addEventListener("click", () => {
                const isPassword = elements.loginPassword.type === "password";
                elements.loginPassword.type = isPassword ? "text" : "password";
                if (elements.iconEyeLogin) {
                    elements.iconEyeLogin.setAttribute("data-lucide", isPassword ? "eye-off" : "eye");
                    if (window.lucide) lucide.createIcons();
                }
            });
        }

        // Modal Kapatma
        if (elements.btnCloseAuthModal) {
            elements.btnCloseAuthModal.addEventListener("click", closeAuthModal);
        }

        // Navbar Profil Rozeti Tıklaması
        if (elements.doctorBadgeBtn) {
            elements.doctorBadgeBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                if (state.currentUser) {
                    toggleUserProfilePopover();
                } else {
                    openAuthModal(true);
                }
            });
        }

        // Popover Çıkış Yap Butonu
        if (elements.btnHeaderLogout) {
            elements.btnHeaderLogout.addEventListener("click", async () => {
                await logoutUser();
            });
        }

        // Giriş Formu Submit
        if (elements.formAuthLogin) {
            elements.formAuthLogin.addEventListener("submit", (e) => {
                e.preventDefault();
                submitLoginForm();
            });
        }

        // Kayıt Formu Submit
        if (elements.formAuthRegister) {
            elements.formAuthRegister.addEventListener("submit", async (e) => {
                e.preventDefault();
                await submitRegisterForm();
            });
        }

        // Dışarı tıklanınca Profil Popover'ı kapat
        document.addEventListener("click", (e) => {
            if (elements.userProfilePopover && elements.userProfilePopover.style.display !== "none") {
                if (!elements.userProfilePopover.contains(e.target) && !elements.doctorBadgeBtn.contains(e.target)) {
                    elements.userProfilePopover.style.display = "none";
                    if (elements.doctorBadgeBtn) elements.doctorBadgeBtn.classList.remove("active");
                }
            }
        });
    }

    function clearAuthAlerts() {
        if (elements.loginAlertBox) {
            elements.loginAlertBox.style.display = "none";
            elements.loginAlertBox.textContent = "";
            elements.loginAlertBox.className = "auth-alert";
        }
        if (elements.registerAlertBox) {
            elements.registerAlertBox.style.display = "none";
            elements.registerAlertBox.textContent = "";
            elements.registerAlertBox.className = "auth-alert";
        }
    }

    function showAuthAlert(box, message, type = "error") {
        if (!box) return;
        box.textContent = message;
        box.className = `auth-alert ${type}`;
        box.style.display = "flex";
    }

    function openAuthModal(canClose = true) {
        if (!elements.authModal) return;
        elements.authModal.style.display = "flex";
        if (elements.btnCloseAuthModal) {
            elements.btnCloseAuthModal.style.display = canClose ? "flex" : "none";
        }
        if (elements.userProfilePopover) elements.userProfilePopover.style.display = "none";
        clearAuthAlerts();
        if (window.lucide) lucide.createIcons();
    }

    function closeAuthModal() {
        if (!elements.authModal) return;
        elements.authModal.style.display = "none";
        clearAuthAlerts();
    }

    function toggleUserProfilePopover() {
        if (!elements.userProfilePopover) return;
        const isHidden = elements.userProfilePopover.style.display === "none";
        elements.userProfilePopover.style.display = isHidden ? "block" : "none";
        if (elements.doctorBadgeBtn) {
            if (isHidden) elements.doctorBadgeBtn.classList.add("active");
            else elements.doctorBadgeBtn.classList.remove("active");
        }
        if (window.lucide) lucide.createIcons();
    }

    // Sunucu hata ayrıntısını okunur metne çevirir (FastAPI doğrulama hataları dizi olarak gelir)
    function formatApiError(detail, fallback) {
        if (!detail) return fallback;
        if (typeof detail === "string") return detail;
        if (Array.isArray(detail)) {
            const fieldNames = { username: "Kullanıcı adı", password: "Parola" };
            return detail.map(d => {
                const field = d && Array.isArray(d.loc) ? d.loc[d.loc.length - 1] : "";
                const label = fieldNames[field] || field;
                return d && d.type === "missing"
                    ? `${label} alanı eksik.`
                    : `${label ? label + ": " : ""}${(d && d.msg) || "Geçersiz değer."}`;
            }).join(" ");
        }
        return fallback;
    }

    function getInitials(name) {
        if (!name) return "Dr";
        const parts = name.replace(/^(Dr\.|Prof\.|Doç\.|Uzm\.)\s*/i, "").trim().split(/\s+/);
        if (parts.length >= 2) {
            return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
        } else if (parts.length === 1 && parts[0].length > 0) {
            return parts[0].substring(0, 2).toUpperCase();
        }
        return "Dr";
    }

    function updateUserUI(user) {
        if (user) {
            const initials = getInitials(user.full_name);
            if (elements.docAvatar) elements.docAvatar.textContent = initials;
            if (elements.docName) elements.docName.textContent = user.full_name;
            if (elements.docRole) elements.docRole.textContent = user.title;

            if (elements.uppAvatar) elements.uppAvatar.textContent = initials;
            if (elements.uppFullName) elements.uppFullName.textContent = user.full_name;
            if (elements.uppRole) elements.uppRole.textContent = user.title;
            if (elements.uppEmail) {
                elements.uppEmail.textContent = user.email || "";
                elements.uppEmail.style.display = user.email ? "" : "none";
            }

            if (elements.printDoctorName) {
                elements.printDoctorName.textContent = `${user.full_name} (${user.title})`;
            }
        } else {
            if (elements.docAvatar) elements.docAvatar.textContent = "Dr";
            if (elements.docName) elements.docName.textContent = "Giriş Yapılmadı";
            if (elements.docRole) elements.docRole.textContent = "Oturum Açın";
        }
        if (window.lucide) lucide.createIcons();
    }

    async function checkAuthStatus() {
        try {
            const res = await fetch("/api/auth/me");
            if (res.ok) {
                const data = await res.json();
                state.currentUser = data.user;
                updateUserUI(data.user);
                return true;
            }
        } catch (err) {
            console.warn("Oturum kontrolü yapılamadı:", err);
        }
        state.currentUser = null;
        updateUserUI(null);
        return false;
    }

    async function submitLoginForm() {
        const username = elements.loginUsername.value.trim();
        const password = elements.loginPassword.value;

        if (!username || !password) {
            showAuthAlert(elements.loginAlertBox, "Lütfen kullanıcı adı ve parolanızı giriniz.");
            return;
        }

        try {
            if (elements.btnLoginSubmit) elements.btnLoginSubmit.disabled = true;
            showAuthAlert(elements.loginAlertBox, "Kimlik doğrulanıyor...", "success");

            const res = await fetch("/api/auth/login", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    username,
                    password,
                    remember: !!(elements.chkRememberMe && elements.chkRememberMe.checked)
                })
            });

            const data = await res.json();
            if (!res.ok) {
                throw new Error(formatApiError(data.detail, "Giriş başarısız oldu."));
            }

            // Başarılı giriş (oturum çerezi sunucu tarafından ayarlandı)
            elements.loginPassword.value = "";
            state.currentUser = data.user;
            updateUserUI(data.user);
            closeAuthModal();

            // Eğer henüz analiz yüklenmediyse örnek vakaları çalıştır
            await loadProtectedData();

        } catch (err) {
            showAuthAlert(elements.loginAlertBox, err.message, "error");
        } finally {
            if (elements.btnLoginSubmit) elements.btnLoginSubmit.disabled = false;
        }
    }

    async function submitRegisterForm() {
        const username = elements.regUsername.value.trim().toLowerCase();
        const password = elements.regPassword.value;
        const passwordConfirm = elements.regPasswordConfirm.value;

        if (!username || !password) {
            showAuthAlert(elements.registerAlertBox, "Lütfen kullanıcı adı ve parola giriniz.");
            return;
        }

        if (password !== passwordConfirm) {
            showAuthAlert(elements.registerAlertBox, "Girdiğiniz parolalar birbiriyle eşleşmiyor.");
            return;
        }

        if (password.length < 8 || !/[A-Za-zÇĞİÖŞÜçğıöşü]/.test(password) || !/\d/.test(password)) {
            showAuthAlert(elements.registerAlertBox, "Parola en az 8 karakter olmalı ve en az bir harf ile bir rakam içermelidir.");
            return;
        }

        try {
            if (elements.btnRegisterSubmit) elements.btnRegisterSubmit.disabled = true;
            showAuthAlert(elements.registerAlertBox, "Hesap oluşturuluyor...", "success");

            const res = await fetch("/api/auth/register", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ username, password })
            });

            const data = await res.json();
            if (!res.ok) {
                throw new Error(formatApiError(data.detail, "Kayıt sırasında hata oluştu."));
            }

            // Başarılı kayıt ve otomatik oturum açma
            elements.regPassword.value = "";
            elements.regPasswordConfirm.value = "";
            state.currentUser = data.user;
            updateUserUI(data.user);
            closeAuthModal();

            await loadProtectedData();

        } catch (err) {
            showAuthAlert(elements.registerAlertBox, err.message, "error");
        } finally {
            if (elements.btnRegisterSubmit) elements.btnRegisterSubmit.disabled = false;
        }
    }

    async function logoutUser() {
        try {
            await fetch("/api/auth/logout", { method: "POST" });
        } catch (err) {
            console.warn("Çıkış isteği iletilemedi:", err);
        }
        state.currentUser = null;
        state.analysisData = null;
        updateUserUI(null);
        if (elements.userProfilePopover) elements.userProfilePopover.style.display = "none";
        openAuthModal(false);
    }

    // Dinamik Bilgi Kartını Güncelle
    function updateModelInfoCard(modelId) {
        const config = MODEL_CONFIGS[modelId];
        if (!config) return;

        if (elements.micBadge) {
            elements.micBadge.className = `mic-badge ${config.badgeClass}`;
            elements.micBadge.innerHTML = `<i data-lucide="${config.icon}"></i> ${escapeHtml(config.badge)}`;
        }
        if (elements.micTag) elements.micTag.textContent = config.tag;
        if (elements.micTitle) elements.micTitle.textContent = config.title;
        if (elements.micDesc) elements.micDesc.textContent = config.desc;

        if (elements.micPillsRow) {
            elements.micPillsRow.innerHTML = config.pills.map(p =>
                `<span class="mic-pill"><i data-lucide="${p.icon}"></i> ${escapeHtml(p.text)}</span>`
            ).join("");
        }

        if (window.lucide) lucide.createIcons();
    }

    // ==========================================
    // MODEL KAYDI VE ÖLÇÜLMÜŞ KIYASLAMA PANELİ
    // Kaynak: /api/benchmark-results  (model_kayitlari.json + model_sonuclari.json)
    // ==========================================
    function escapeHtml(v) {
        return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }

    const fmtPct = v => (v === null || v === undefined) ? "-" : `%${Number(v).toFixed(2)}`;
    const fmtNum = (v, d = 1) => (v === null || v === undefined) ? "-" : Number(v).toFixed(d);

    function buildModelConfig(m) {
        const r = m.sonuc || {};
        const seg = !!m.bolutleme;
        const pills = [
            seg ? { icon: "scan", text: `${m.bolutleme} ön bölütleme` } : { icon: "image", text: "Ön bölütleme yok (ham röntgen)" },
            { icon: "cpu", text: [m.encoder, m.decoder].filter(Boolean).join(" + ") }
        ];
        if (m.durum === "egitim_bekleniyor") pills.push({ icon: "hourglass", text: "Eğitim bekleniyor" });
        else if (r.bleu4 !== undefined) pills.push({ icon: "bar-chart-2", text: `BLEU-4 ${fmtPct(r.bleu4)} · ROUGE-L ${fmtPct(r.rougeL)}` });
        else pills.push({ icon: "alert-circle", text: "Henüz ölçülmedi" });
        return {
            id: m.id,
            sira: m.sira,
            yuklu: m.yuklu,
            durum: m.durum,
            bolutleme: m.bolutleme,
            name: `${m.sira}. ${m.ad}`,
            tarif: m.tarif || "v1",
            onerilen: !!m.varsayilan,
            badge: (m.varsayilan ? "Önerilen · " : "") + (seg ? "Ön Bölütlemeli" : "Ön Bölütlemesiz"),
            badgeClass: seg ? "badge-v3" : "badge-v0",
            icon: seg ? "scan" : "image",
            tag: `Eğitim girdisi: ${m.egitim_girdisi === "maskeli" ? "akciğeri ayrılmış görüntü" : "ham röntgen"}`,
            title: m.ad,
            desc: m.aciklama || "",
            pills
        };
    }

    async function loadModelRegistry() {
        try {
            const res = await fetch("/api/benchmark-results");
            if (!res.ok) return;
            const data = await res.json();
            state.benchmark = data;

            MODEL_CONFIGS = {};
            data.modeller.filter(m => m.tur === "rapor").forEach(m => { MODEL_CONFIGS[m.id] = buildModelConfig(m); });

            if (!state.selectedModel || !MODEL_CONFIGS[state.selectedModel] || !MODEL_CONFIGS[state.selectedModel].yuklu) {
                state.selectedModel = data.varsayilan_model;
            }
            fillModelDropdown();
            updateModelInfoCard(state.selectedModel);
            renderBenchmark(data);
            renderInfoModal(data);
        } catch (err) {
            console.warn("Model kaydı yüklenemedi:", err);
        }
    }

    function fillModelDropdown() {
        const dd = elements.modelSelectDropdown;
        if (!dd) return;
        const secenek = c => {
            const ek = (c.onerilen ? "  ★ Önerilen" : "") + (c.yuklu ? "" : " (eğitim bekleniyor)");
            return `<option value="${escapeHtml(c.id)}" ${c.yuklu ? "" : "disabled"} ${c.id === state.selectedModel ? "selected" : ""}>${escapeHtml(c.name + ek)}</option>`;
        };
        const gruplar = [["v2", "V2 eğitim: kodlayıcı karşılaştırması (önerilen yöntem)"], ["v1", "V1 eğitim: ilk modeller"]];
        const hepsi = Object.values(MODEL_CONFIGS).sort((a, b) => a.sira - b.sira);
        dd.innerHTML = gruplar.map(([tarif, etiket]) => {
            const grup = hepsi.filter(c => (c.tarif || "v1") === tarif);
            return grup.length ? `<optgroup label="${escapeHtml(etiket)}">${grup.map(secenek).join("")}</optgroup>` : "";
        }).join("");
    }

    function selectModel(modelId) {
        if (!MODEL_CONFIGS[modelId] || !MODEL_CONFIGS[modelId].yuklu) return;
        state.selectedModel = modelId;
        if (elements.modelSelectDropdown) elements.modelSelectDropdown.value = modelId;
        updateModelInfoCard(modelId);
        if (state.analysisData) renderActiveModel(modelId, state.analysisData);
    }

    // Seçili model ön bölütleme kullanmıyorsa YOLO bölümünü "kullanılmıyor" olarak işaretle
    function applySegmentationState(modelData) {
        const segVar = !!(modelData && modelData.bolutleme);
        if (elements.noSegNotice) {
            elements.noSegNotice.style.display = segVar ? "none" : "flex";
            if (!segVar && elements.noSegNoticeText) {
                elements.noSegNoticeText.textContent =
                    `${modelData.name || "Seçili model"} ön bölütleme kullanmaz; raporu ham röntgenden üretir. ` +
                    "YOLO görüntüleri ve metrikleri yalnızca karşılaştırma için gösterilmektedir.";
            }
        }
        [elements.yoloDiceBadgeCard, elements.segMetricsGrid].forEach(el => {
            if (el) el.classList.toggle("is-unused", !segVar);
        });
    }

    function renderBenchmark(data) {
        const modeller = data.modeller || [];
        const seg = modeller.find(m => m.tur === "bolutleme");
        const rapor = modeller.filter(m => m.tur === "rapor").sort((a, b) => a.sira - b.sira);
        const olculen = rapor.filter(m => m.sonuc && m.sonuc.bleu4 !== undefined);

        // ---- 1. Bölütleme tablosu
        if (elements.benchSegTable && seg) {
            const r = seg.sonuc || {};
            elements.benchSegTable.innerHTML = `
                <thead><tr>
                    <th>#</th><th>Model</th><th>Eğitim Girdisi</th><th>Dice</th><th>IoU</th><th>Precision</th>
                    <th>Recall</th><th>mAP50</th><th>mAP50-95</th><th>Ort. Maske Alanı</th><th>Epoch</th><th>Test Görüntüsü</th>
                </tr></thead>
                <tbody>
                    <tr class="row-v3-recommended">
                        <td>${seg.sira}</td>
                        <td><div class="model-cell"><strong>${escapeHtml(seg.ad)}</strong><span class="model-cell-sub">${escapeHtml(seg.aciklama || "")}</span></div></td>
                        <td>Ham röntgen</td>
                        <td><strong class="text-success">${fmtPct(r.dice)}</strong></td>
                        <td>${fmtPct(r.iou)}</td><td>${fmtPct(r.precision)}</td><td>${fmtPct(r.recall)}</td>
                        <td>${fmtPct(r.map50)}</td><td>${fmtPct(r.map50_95)}</td><td>${fmtPct(r.maske_orani)}</td>
                        <td>${r.epoch ? `${r.epoch} / ${r.epoch_toplam}` : "-"}</td>
                        <td>${r.goruntu_sayisi ?? "-"}</td>
                    </tr>
                </tbody>`;
        }

        // ---- 2. Rapor modelleri tablosu (her metrikte en iyi değer vurgulanır)
        const metrikler = [
            ["bleu1", "BLEU-1"], ["bleu2", "BLEU-2"], ["bleu3", "BLEU-3"], ["bleu4", "BLEU-4"],
            ["rouge1", "ROUGE-1"], ["rouge2", "ROUGE-2"], ["rougeL", "ROUGE-L"], ["meteor", "METEOR"],
            ["ce_f1", "CE-F1 (yakl.)"], ["ort_guven", "Ort. Güven"], ["benzersiz_rapor_orani", "Benzersiz Rapor"]
        ];
        const enIyi = {};
        metrikler.forEach(([k]) => {
            const vals = olculen.map(m => m.sonuc[k]).filter(v => v !== null && v !== undefined);
            enIyi[k] = vals.length ? Math.max(...vals) : null;
        });
        const durumHucresi = m => {
            if (m.durum === "egitim_bekleniyor") {
                return `<span class="bench-status wait"><i data-lucide="hourglass"></i> Eğitim bekleniyor</span>
                        <code class="bench-cmd">python train_rapor_modeli.py --model ${escapeHtml(m.id)}</code>`;
            }
            if (!m.sonuc) {
                return `<span class="bench-status warn"><i data-lucide="alert-circle"></i> Ölçülmedi</span>
                        <code class="bench-cmd">python degerlendir_rapor_modelleri.py --model ${escapeHtml(m.id)}</code>`;
            }
            const ep = m.sonuc.epoch ? ` · ${m.sonuc.epoch}/${m.sonuc.epoch_toplam} epoch` : "";
            const secim = m.sonuc.secim ? `<span class="model-cell-sub">${escapeHtml(m.sonuc.secim)}</span>` : "";
            return `<span class="bench-status ok"><i data-lucide="check"></i> ${m.sonuc.goruntu_sayisi} görüntü${ep}</span>${secim}`;
        };
        if (elements.benchReportTable) {
            elements.benchReportTable.innerHTML = `
                <thead><tr>
                    <th>#</th><th>Model</th><th>Ön Bölütleme</th><th>Encoder</th><th>Decoder</th>
                    ${metrikler.map(([, ad]) => `<th>${ad}</th>`).join("")}
                    <th>Ort. Uzunluk (kelime)</th><th>Süre (ms)</th><th>Durum</th><th>İşlem</th>
                </tr></thead>
                <tbody>
                ${rapor.map(m => {
                    const r = m.sonuc || {};
                    const hucre = ([k]) => {
                        const v = r[k];
                        const best = enIyi[k] !== null && v === enIyi[k] && olculen.length > 1;
                        return `<td>${best ? `<strong class="text-success">${fmtPct(v)}</strong>` : fmtPct(v)}</td>`;
                    };
                    const sure = r.ort_sure_ms !== undefined ? fmtNum((r.ort_sure_ms || 0) + (r.yolo_sure_ms || 0), 0) : "-";
                    return `<tr class="${m.id === data.varsayilan_model ? "row-v3-recommended" : ""} ${m.durum === "egitim_bekleniyor" ? "bench-row-muted" : ""}">
                        <td>${m.sira}</td>
                        <td><div class="model-cell"><strong>${escapeHtml(m.ad)}</strong><span class="model-cell-sub">${escapeHtml(m.aciklama || "")}</span></div></td>
                        <td>${m.bolutleme ? `<span class="pill-check"><i data-lucide="check"></i> ${escapeHtml(m.bolutleme)}</span>` : `<span class="pill-cross"><i data-lucide="x"></i> Yok (ham röntgen)</span>`}</td>
                        <td>${escapeHtml(m.encoder || "-")}</td><td>${escapeHtml(m.decoder || "-")}</td>
                        ${metrikler.map(hucre).join("")}
                        <td>${r.ort_uzunluk !== undefined ? `${fmtNum(r.ort_uzunluk)} <span class="model-cell-sub">ref: ${fmtNum(r.ref_ort_uzunluk)}</span>` : "-"}</td>
                        <td>${sure}</td>
                        <td>${durumHucresi(m)}</td>
                        <td>${m.yuklu ? `<button class="btn btn-outline btn-xs btn-switch-model" data-model="${escapeHtml(m.id)}">Bu modeli seç</button>` : "-"}</td>
                    </tr>`;
                }).join("")}
                </tbody>`;
        }

        // ---- 3. Açıklama notu
        if (elements.benchNote) {
            const eksik = olculen.filter(m => m.sonuc.goruntu_sayisi < data.dataset_info.test_count);
            const meteorYok = olculen.length && olculen.every(m => m.sonuc.meteor === null || m.sonuc.meteor === undefined);
            elements.benchNote.innerHTML = [
                `Tüm değerler <code>degerlendir_rapor_modelleri.py</code> ile ${data.dataset_info.test_count.toLocaleString("tr-TR")} görüntülük test setinde, web uygulamasıyla aynı akışla (ham röntgen → [YOLO] → rapor modeli) ölçülür. BLEU corpus düzeyinde, ROUGE F1 ortalaması olarak hesaplanır.`,
                "<b>Benzersiz Rapor</b>: test setindeki farklı rapor sayısının görüntü sayısına oranı. Düşük değer, modelin görüntüden bağımsız kalıp rapor ürettiğini gösterir.",
                "<b>CE-F1 (yaklaşık)</b>: klinik etkinlik. Üretilen ve gerçek raporun FINDINGS + IMPRESSION bölümlerinden 14 CheXpert gözlemi aynı kural tabanlı etiketleyiciyle (<code>klinik_etiketleyici.py</code>, olumsuzluk dikkate alınarak) çıkarılır; mikro F1 verilir. Resmî CheXpert/CheXbert etiketleyicisi olmadığı için literatürle birebir karşılaştırılmamalıdır. <b>Ort. Güven</b>: üretilen kelimelere modelin verdiği ortalama olasılık.",
                eksik.length ? `<span class="text-warning">Uyarı: ${eksik.map(m => escapeHtml(m.ad)).join(", ")} yalnızca ${eksik.map(m => m.sonuc.goruntu_sayisi).join("/")} görüntüde ölçülmüş (deneme ölçümü); tam test seti için betiği --limit olmadan çalıştırın.</span>` : "",
                meteorYok ? "METEOR için bir kez <code>python -m nltk.downloader wordnet omw-1.4</code> çalıştırıp ölçümü yenileyin." : ""
            ].filter(Boolean).map(t => `<span class="bench-note-line">${t}</span>`).join("");
        }

        // ---- 4. Özet kartları
        if (elements.benchKpiGrid) {
            const enIyiModel = k => olculen.length ? olculen.reduce((a, b) => (b.sonuc[k] > a.sonuc[k] ? b : a)) : null;
            const b4 = enIyiModel("bleu4"), rl = enIyiModel("rougeL");
            const ceVar = olculen.filter(m => m.sonuc.ce_f1 !== undefined && m.sonuc.ce_f1 !== null);
            const ce = ceVar.length ? ceVar.reduce((a, b) => (b.sonuc.ce_f1 > a.sonuc.ce_f1 ? b : a)) : null;
            const sr = seg && seg.sonuc ? seg.sonuc : {};
            const bekleyen = rapor.filter(m => m.durum === "egitim_bekleniyor").length;
            const kart = (icon, label, val, sub, vurgu) => `
                <div class="b-kpi-card ${vurgu ? "highlight-kpi" : ""}">
                    <div class="b-kpi-icon"><i data-lucide="${icon}"></i></div>
                    <div class="b-kpi-info">
                        <span class="b-kpi-label">${label}</span>
                        <div class="b-kpi-val-row"><span class="b-kpi-val">${val}</span></div>
                        <span class="b-kpi-sub">${sub}</span>
                    </div>
                </div>`;
            elements.benchKpiGrid.innerHTML =
                kart("award", "En Yüksek BLEU-4", b4 ? fmtPct(b4.sonuc.bleu4) : "-", b4 ? escapeHtml(b4.ad) : "Henüz ölçüm yok", true) +
                kart("file-text", "En Yüksek ROUGE-L", rl ? fmtPct(rl.sonuc.rougeL) : "-", rl ? escapeHtml(rl.ad) : "Henüz ölçüm yok") +
                kart("stethoscope", "En Yüksek Klinik Doğruluk (CE-F1)", ce ? fmtPct(ce.sonuc.ce_f1) : "-", ce ? escapeHtml(ce.ad) : "Ölçüm yenilenmeli") +
                kart("scan", "YOLO11-seg Akciğer Bölütleme", `${fmtPct(sr.dice)} Dice`, `IoU ${fmtPct(sr.iou)} · mAP50 ${fmtPct(sr.map50)}`) +
                kart("list-checks", "Ölçülen Rapor Modeli", `${olculen.length} / ${rapor.length}`,
                     bekleyen ? `${bekleyen} model eğitim bekliyor` : "Tüm modeller hazır");
        }

        // ---- 5. Ablasyon: yalnızca tek bir bileşeni farklı olan model çiftleri karşılaştırılır
        if (elements.benchAblationGrid) {
            const ciftler = [];
            rapor.forEach(a => rapor.forEach(b => {
                if (a === b) return;
                const ayniMimari = a.encoder === b.encoder && a.decoder === b.decoder;
                const ayniSeg = (a.bolutleme || null) === (b.bolutleme || null);
                if (ayniMimari && !a.bolutleme && b.bolutleme) {
                    ciftler.push({ tip: "YOLO ön bölütlemesinin katkısı", icon: "scissors", baz: a, yeni: b, alt: `${a.encoder} + ${a.decoder}` });
                } else if (ayniSeg && !ayniMimari && a.temel && !b.temel && (a.tarif || "v1") === (b.tarif || "v1")) {
                    // Mimari karşılaştırması yalnızca aynı eğitim yöntemindeki temel modele göre (kart patlamasını önler)
                    ciftler.push({ tip: "Mimari (encoder + decoder) katkısı", icon: "cpu", baz: a, yeni: b,
                                   alt: `${a.bolutleme ? "Ön bölütlemeli" : "Ön bölütlemesiz"} · ${(a.tarif || "v1").toUpperCase()} eğitim` });
                }
            }));
            const fark = (k, a, b) => {
                const va = a.sonuc && a.sonuc[k], vb = b.sonuc && b.sonuc[k];
                if (va === undefined || vb === undefined || va === null || vb === null) return null;
                return { mutlak: vb - va, goreli: va ? ((vb - va) / va) * 100 : null };
            };
            elements.benchAblationGrid.innerHTML = ciftler.length ? ciftler.map(c => {
                const hazir = c.baz.sonuc && c.yeni.sonuc;
                const eksik = [c.baz, c.yeni].filter(m => !m.sonuc).map(m => m.durum === "egitim_bekleniyor" ? `${m.ad} eğitilmeli` : `${m.ad} ölçülmeli`);
                const satir = ([k, ad]) => {
                    const f = fark(k, c.baz, c.yeni);
                    if (!f) return "";
                    const cls = f.mutlak > 0 ? "abl-up" : (f.mutlak < 0 ? "abl-down" : "");
                    const gor = f.goreli === null ? "" : ` (${f.goreli > 0 ? "+" : ""}${f.goreli.toFixed(1)}%)`;
                    return `<tr><td>${ad}</td><td>${fmtPct(c.baz.sonuc[k])}</td><td>${fmtPct(c.yeni.sonuc[k])}</td>
                            <td class="${cls}">${f.mutlak > 0 ? "+" : ""}${f.mutlak.toFixed(2)} puan${gor}</td></tr>`;
                };
                return `
                <div class="ablation-analysis-card">
                    <div class="aac-header aac-yolo">
                        <div class="aac-icon"><i data-lucide="${c.icon}"></i></div>
                        <div><h4>${escapeHtml(c.tip)}</h4><span class="aac-tag">${escapeHtml(c.alt)}</span></div>
                    </div>
                    <div class="aac-body">
                        <p class="aac-desc"><b>${escapeHtml(c.baz.ad)}</b> → <b>${escapeHtml(c.yeni.ad)}</b></p>
                        ${hazir ? `<table class="abl-table"><thead><tr><th>Metrik</th><th>Önce</th><th>Sonra</th><th>Fark</th></tr></thead>
                            <tbody>${[["bleu4", "BLEU-4"], ["rougeL", "ROUGE-L"], ["meteor", "METEOR"], ["ce_f1", "CE-F1"], ["benzersiz_rapor_orani", "Benzersiz Rapor"]].map(satir).join("")}</tbody></table>`
                          : `<p class="bench-status wait"><i data-lucide="hourglass"></i> Karşılaştırma için: ${escapeHtml(eksik.join(", "))}.</p>`}
                    </div>
                </div>`;
            }).join("") : `<p class="bench-note">Karşılaştırılabilir model çifti yok.</p>`;
        }

        // ---- 6. Grafik
        if (elements.benchChartArea) {
            const grup = (k, ad) => {
                const maks = Math.max(1, ...olculen.map(m => m.sonuc[k] || 0));
                return `<div class="bench-chart-group"><h5>${ad}</h5>${olculen.map(m => `
                    <div class="bench-bar-row">
                        <span class="bench-bar-label">${m.sira}. ${escapeHtml(m.kisa_ad || m.ad)}</span>
                        <div class="bench-bar-track"><div class="bench-bar-fill ${m.bolutleme ? "seg" : "raw"}" style="width:${((m.sonuc[k] || 0) / maks) * 100}%"></div></div>
                        <span class="bench-bar-val">${fmtPct(m.sonuc[k])}</span>
                    </div>`).join("")}</div>`;
            };
            elements.benchChartArea.innerHTML = olculen.length
                ? grup("bleu4", "BLEU-4") + grup("rougeL", "ROUGE-L") + (olculen.some(m => m.sonuc.ce_f1 != null) ? grup("ce_f1", "Klinik Doğruluk (CE-F1, yaklaşık)") : "") + grup("benzersiz_rapor_orani", "Benzersiz Rapor Oranı") +
                  `<p class="bench-note"><span class="bench-legend seg"></span> Ön bölütlemeli &nbsp; <span class="bench-legend raw"></span> Ön bölütlemesiz</p>`
                : `<p class="bench-note">Henüz ölçülmüş rapor modeli yok.</p>`;
        }

        // ---- 7. Alt bilgi
        if (elements.benchFooterText) {
            elements.benchFooterText.textContent = `${olculen.length} rapor modeli ölçüldü · ${data.dataset_info.test_count.toLocaleString("tr-TR")} test görüntüsü`;
        }
        if (elements.benchFooterBadge && seg && seg.sonuc) {
            elements.benchFooterBadge.textContent = `YOLO11-seg: ${fmtPct(seg.sonuc.dice)} Dice | ${fmtPct(seg.sonuc.map50)} mAP50`;
        }
        if (window.lucide) lucide.createIcons();
    }

    // ==========================================
    // RAPOR DİLİ (raporun tamamı tek dilde)
    // ==========================================
    const RAPOR_METIN = {
        tr: {
            sec_exam: "TETKİK", sec_ind: "KLİNİK ENDİKASYON", sec_find: "RADYOLOJİK BULGULAR", sec_imp: "SONUÇ VE İZLENİM",
            report_title: "Yapay Zeka Tarafından Üretilen Radyoloji Raporu",
            advice_title: "Klinik Karar Destek Tavsiyesi",
            editor_label: "Nihai Radyoloji Rapor Metni:", icd_label: "Önerilen ICD-10 Tanı Kodları:", qt_label: "Hızlı İfade Ekle:",
            summary_default: "Klinik değerlendirme tamamlandı.",
            mt_notice: "Türkçe metin, modelin İngilizce raporundan yerel makine çevirisiyle üretilmiştir. Klinik karar için İngilizce orijinali esas alınız.",
            mt_unavailable: "Türkçe çeviri şu anda kullanılamıyor; rapor İngilizce gösteriliyor.",
            copied: "Radyoloji raporu panoya kopyalandı!",
            gt_note: "Her iki rapor da İngilizce orijinallerinden makine çevirisiyle gösterilmektedir. BLEU/ROUGE metrikleri İngilizce orijinal metinler üzerinden hesaplanır.",
            gt_note_no_tr: "Doktor raporunun Türkçe çevirisi yapılamadı. BLEU/ROUGE metrikleri İngilizce orijinal metinler üzerinden hesaplanır.",
            gt_none: "Bu vaka için veri setinde doktor raporu yok (manuel yüklenen röntgen).",
            p_inst: "T.C. SAĞLIK BİLİMLERİ ENSTİTÜSÜ", p_dept: "RADYOLOJİ VE GÖRÜNTÜLEME ANABİLİM DALI",
            p_sub: "Yapay Zeka Destekli Göğüs Radyografisi İnceleme Raporu", p_img_orig: "Orijinal Radyografi",
            p_img_seg: "YOLO Akciğer Bölütlemesi", p_report: "RADYOLOJİ RAPORU", p_no: "Rapor No:", p_date: "Tarih:",
            p_protocol: "Protokol:", p_patient: "Hasta ID / Dosya:", p_exam: "Tetkik Adı:", p_exam_val: "Akciğer Grafisi (PA / AP)",
            p_model: "Yapay Zeka Modeli:", p_triage: "Klinik Triyaj Seviyesi:", p_segconf: "Bölütleme Güveni:",
            p_area: "Akciğer Alanı:", p_icd: "Önerilen ICD-10:",
            p_disclaimer: "Bu rapor, yapay zeka klinik karar destek sistemi (CDSS) yardımıyla hazırlanmış olup hekim onayına tabidir.",
            p_stamp: "[ ELEKTRONİK ONAY VE İMZA ]"
        },
        en: {
            sec_exam: "EXAMINATION", sec_ind: "INDICATION", sec_find: "FINDINGS", sec_imp: "IMPRESSION",
            report_title: "AI-Generated Radiology Report",
            advice_title: "Clinical Decision Support Advice",
            editor_label: "Final Radiology Report Text:", icd_label: "Suggested ICD-10 Codes:", qt_label: "Insert Phrase:",
            summary_default: "Clinical assessment completed.",
            mt_notice: "", mt_unavailable: "",
            copied: "Radiology report copied to clipboard!",
            gt_note: "", gt_note_no_tr: "",
            gt_none: "No reference report in the dataset for this case (manually uploaded image).",
            p_inst: "INSTITUTE OF HEALTH SCIENCES", p_dept: "DEPARTMENT OF RADIOLOGY AND IMAGING",
            p_sub: "AI-Assisted Chest Radiograph Report", p_img_orig: "Original Radiograph",
            p_img_seg: "YOLO Lung Segmentation", p_report: "RADIOLOGY REPORT", p_no: "Report No:", p_date: "Date:",
            p_protocol: "Protocol:", p_patient: "Patient ID / File:", p_exam: "Examination:", p_exam_val: "Chest Radiograph (PA / AP)",
            p_model: "AI Model:", p_triage: "Clinical Triage Level:", p_segconf: "Segmentation Confidence:",
            p_area: "Lung Area:", p_icd: "Suggested ICD-10:",
            p_disclaimer: "This report was prepared with the assistance of an AI clinical decision support system (CDSS) and is subject to physician approval.",
            p_stamp: "[ ELECTRONIC APPROVAL AND SIGNATURE ]"
        }
    };
    const BOLUM_SIRASI = [["examination", "sec_exam"], ["indication", "sec_ind"], ["findings", "sec_find"], ["impression", "sec_imp"]];

    function rt(anahtar) {
        return (RAPOR_METIN[state.reportLang] || RAPOR_METIN.tr)[anahtar] ?? RAPOR_METIN.tr[anahtar] ?? "";
    }

    // Seçilen dilde bölümler + tek dilde tam metin
    function raporMetni(vlm) {
        let lang = state.reportLang;
        let sections = lang === "tr" ? vlm.sections_tr : (vlm.sections_en || vlm.sections);
        let ceviriYok = false;
        if (!sections) {           // Türkçe çeviri yapılamadıysa İngilizce göster (karışık dil yerine)
            sections = vlm.sections_en || vlm.sections;
            lang = "en";
            ceviriYok = true;
        }
        const basliklar = RAPOR_METIN[lang];
        const text = BOLUM_SIRASI.map(([k, b]) => `${basliklar[b]}:\n${sections[k] || "-"}`).join("\n\n");
        return { sections, text, ceviriYok };
    }

    function applyReportLanguage() {
        document.querySelectorAll("[data-i18n]").forEach(el => {
            const metin = rt(el.dataset.i18n);
            if (metin) el.textContent = metin;
        });
        document.querySelectorAll(".template-chip").forEach(chip => {
            const etiket = chip.dataset[state.reportLang === "en" ? "labelEn" : "labelTr"];
            if (etiket) chip.textContent = etiket;
        });
        if (elements.reportLangToggle) {
            elements.reportLangToggle.querySelectorAll(".rl-btn").forEach(b => b.classList.toggle("active", b.dataset.lang === state.reportLang));
        }
        document.documentElement.dataset.reportLang = state.reportLang;
    }

    // Sistem Durumu Kontrolü
    async function checkSystemStatus() {
        try {
            const res = await fetch("/api/status");
            const data = await res.json();
            if (data.cuda_available) {
                elements.statusLabel.textContent = `YOLO & VLM Hazır (${data.gpu_name} - CUDA Aktif)`;
            } else {
                elements.statusLabel.textContent = "YOLO & VLM Hazır (CPU Modu)";
            }
        } catch (err) {
            console.error("Sistem durumu alınamadı:", err);
            elements.statusLabel.textContent = "Sunucu Bağlantısı Bekleniyor...";
        }
    }

    // Örnek Vakaları Yükle
    async function loadSampleCases() {
        try {
            const res = await fetch("/api/samples");
            const data = await res.json();

            // Öne Çıkan Kartları Oluştur
            if (data.featured && elements.featuredGrid) {
                elements.featuredGrid.innerHTML = "";
                data.featured.forEach((item, idx) => {
                    const card = document.createElement("div");
                    card.className = "featured-item";
                    card.dataset.id = item.id;
                    card.innerHTML = `
                        <div class="fi-top">
                            <span class="fi-badge" style="background:${item.badge_color}22; color:${item.badge_color}; border:1px solid ${item.badge_color}44">${item.category}</span>
                        </div>
                        <div class="fi-title">${item.title}</div>
                        <div class="fi-finding">${item.finding}</div>
                    `;
                    card.addEventListener("click", () => selectSampleCase(item.id, card));
                    elements.featuredGrid.appendChild(card);
                });

                // Varsayılan olarak ilk vakayı hemen seç ve çalıştır! (Eğer oturum açıksa)
                if (data.featured.length > 0 && state.currentUser) {
                    const firstCard = elements.featuredGrid.querySelector(".featured-item");
                    selectSampleCase(data.featured[0].id, firstCard);
                }
            }

            // Tüm 2354 Test Veri Listesini Doldur
            if (data.sample_ids && elements.datasetList) {
                renderDatasetList(data.sample_ids);
            }
        } catch (err) {
            console.error("Örnek vakalar yüklenemedi:", err);
        }
    }

    function renderDatasetList(list) {
        elements.datasetList.innerHTML = "";
        list.forEach(id => {
            const li = document.createElement("li");
            li.className = "dataset-item";
            li.dataset.id = id;
            li.innerHTML = `
                <span>${id.substring(0, 24)}...</span>
                <i data-lucide="play" style="width:12px;height:12px"></i>
            `;
            li.addEventListener("click", () => {
                selectSampleCase(id);
                document.querySelectorAll(".dataset-item").forEach(el => el.classList.remove("active"));
                li.classList.add("active");
            });
            elements.datasetList.appendChild(li);
        });
        if (window.lucide) lucide.createIcons();
    }

    // ==========================================
    // 4. ANALİZ VE ÇIKARIM ÇAĞRISI
    // ==========================================
    async function selectSampleCase(sampleId, cardEl = null) {
        if (!state.currentUser) {
            openAuthModal(false);
            return;
        }
        if (state.isAnalyzing) return;
        state.activeCaseId = sampleId;

        if (cardEl) {
            document.querySelectorAll(".featured-item").forEach(el => el.classList.remove("active"));
            cardEl.classList.add("active");
        }

        elements.activeCaseTag.textContent = `Seçili Vaka: ${sampleId.substring(0, 16)}...`;

        const formData = new FormData();
        formData.append("sample_id", sampleId);
        formData.append("model_version", state.selectedModel);
        await runAnalysis(formData);
    }

    async function analyzeUploadedFile(file) {
        if (!state.currentUser) {
            openAuthModal(false);
            return;
        }
        if (state.isAnalyzing) return;
        state.activeCaseId = file.name;
        elements.activeCaseTag.textContent = `Yüklenen Dosya: ${file.name}`;

        const formData = new FormData();
        formData.append("file", file);
        formData.append("model_version", state.selectedModel);
        await runAnalysis(formData);
    }

    async function runAnalysis(formData) {
        state.isAnalyzing = true;
        showLoading(true);

        try {
            elements.loadingStageTitle.textContent = "1/3 YOLO Lezyon/Akciğer Bölütlemesi Yapılıyor...";
            elements.loadingStageDesc.textContent = "YOLO11-seg akciğerleri bölütlüyor; ardından kayıtlı tüm rapor modelleri çalıştırılıyor.";

            const res = await fetch("/api/analyze", {
                method: "POST",
                body: formData
            });

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(formatApiError(errData.detail, "Analiz sırasında sunucu hatası oluştu."));
            }

            elements.loadingStageTitle.textContent = "2/3 [V3], [V2], [V1] ve [V0] Modelleri Çıkarım Yapıyor...";
            elements.loadingStageDesc.textContent = "YOLO'lu/YOLO'suz DenseNet+Transformer ve ResNet+LSTM (2x2 Ablasyon Matrisi) raporları üretiliyor.";

            const data = await res.json();
            state.analysisData = data;

            // Sonuçları arayüze yerleştir
            renderAnalysisResults(data);

        } catch (err) {
            console.error("Analiz Hatası:", err);
            alert(`Hata: ${err.message}`);
        } finally {
            state.isAnalyzing = false;
            showLoading(false);
        }
    }

    function showLoading(show) {
        elements.stageLoading.style.display = show ? "flex" : "none";
        elements.stagePlaceholder.style.display = "none";
    }

    // ==========================================
    // 5. SONUÇLARIN ARAYÜZE GİYDİRİLMESİ
    // ==========================================
    function renderAnalysisResults(data) {
        const { images, segmentation_metrics, timing } = data;

        // 1. Görselleri Sahneye Yerleştir
        elements.splitImgBefore.src = images.original;
        elements.splitImgAfter.src = images.mask_overlay;
        elements.singleStageImg.src = images.mask_overlay;

        // Sahneyi göster
        setViewerMode(state.currentMode);

        // 2. Segmentasyon Metrikleri
        elements.valDetectionCount.textContent = segmentation_metrics.has_mask ? `${segmentation_metrics.detection_count} Bölge` : "Tespit Yok";
        elements.valYoloConf.textContent = segmentation_metrics.avg_confidence > 0 ? `%${segmentation_metrics.avg_confidence}` : "-";
        elements.valAreaRatio.textContent = `%${segmentation_metrics.mask_area_ratio}`;
        elements.valYoloTime.textContent = `${timing.yolo_ms} ms`;

        // 3. Seçili Modele Ait Rapor ve Metrikleri Giydir
        renderActiveModel(state.selectedModel, data);

        // İkonları tazele
        if (window.lucide) lucide.createIcons();
    }

    // Seçilen Modele Göre Raporu, CDSS Triyajını ve Metrikleri Anlık Olarak Güncelle
    // ================= AÇIKLANABİLİRLİK (XAI) =================
    // Bulgu (klinik) kelimeleri: "Bulgu kelimeleri" görünümünde yalnızca bunların dikkati ortalanır
    const KLINIK_KELIMELER = /^(effusions?|pneumothorax|cardiomegaly|edema|opacit(y|ies)|consolidation|atelectasis|pneumonia|nodules?|mass|enlarged|enlargement|congestion|infiltrates?|fracture|tube|catheter|line|pacemaker|right|left|bilateral|basilar|bibasilar|apical|base|bases|lobe|heart|cardiac|mediastinal|hilar|pleural|lung|lungs|normal|clear|stable|unchanged|mild|moderate|severe|small|large)$/i;

    const xaiState = { veri: null, img: null, secili: null, girdi: null };

    function jetRenk(v) {
        // 0..1 -> mavi..kırmızı (jet)
        const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
        const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
        const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
        return [r * 255, g * 255, b * 255];
    }

    function ortalamaHarita(dikkat, indeksler) {
        const n = dikkat[0].length, top = new Array(n).fill(0);
        let say = 0;
        indeksler.forEach(i => { if (dikkat[i]) { dikkat[i].forEach((v, j) => { top[j] += v; }); say++; } });
        return say ? top.map(v => v / say) : null;
    }

    // 7x7 haritadaki en yüksek hücreyi anatomik bölgeye çevirir (PA görüntü: görüntünün solu = hastanın sağı)
    function bolgeAdi(harita, izgara) {
        let enb = 0;
        harita.forEach((v, i) => { if (v > harita[enb]) enb = i; });
        const satir = Math.floor(enb / izgara), sutun = enb % izgara;
        const dikey = satir < izgara / 3 ? "üst" : (satir < (2 * izgara) / 3 ? "orta" : "alt");
        const orta = Math.floor(izgara / 2);
        const yatay = sutun < orta ? "hastanın sağı" : (sutun > orta ? "hastanın solu" : "orta hat (mediasten)");
        return `${dikey} zon, ${yatay}`;
    }

    // Odak: dikkatin en yoğun 5 bölgede toplanan payı (49 bölgeye eşit dağılımda ~%10)
    function odakPayi(harita) {
        const top = harita.reduce((a, b) => a + b, 0) || 1;
        return [...harita].sort((x, y) => y - x).slice(0, 5).reduce((a, b) => a + b, 0) / top;
    }

    function xaiCiz(harita) {
        const cv = elements.xaiCanvas, img = xaiState.img;
        if (!cv) return;
        const ctx = cv.getContext("2d");
        if (!img || !img.complete || !img.naturalWidth) {
            ctx.clearRect(0, 0, cv.width, cv.height);
            return;
        }
        // Tuval görüntünün en-boy oranını korur; model girdisi 224x224'e gerilerek verildiği için 7x7 ızgara tüm görüntüye yayılır
        const olcek = 448 / Math.max(img.naturalWidth, img.naturalHeight);
        cv.width = Math.round(img.naturalWidth * olcek);
        cv.height = Math.round(img.naturalHeight * olcek);
        ctx.drawImage(img, 0, 0, cv.width, cv.height);
        if (!harita || (elements.chkXaiOverlay && !elements.chkXaiOverlay.checked)) return;

        const n = xaiState.veri.izgara || 7, K = 112;
        const mn = Math.min(...harita), mx = Math.max(...harita), aralik = (mx - mn) || 1;
        const norm = harita.map(v => (v - mn) / aralik);
        const kucuk = document.createElement("canvas");
        kucuk.width = K; kucuk.height = K;
        const kctx = kucuk.getContext("2d"), id = kctx.createImageData(K, K);
        for (let y = 0; y < K; y++) {
            for (let x = 0; x < K; x++) {
                // çift doğrusal (bilinear) aradeğerleme: hücre merkezleri arasında
                const gx = Math.max(0, Math.min(n - 1, (x + 0.5) / K * n - 0.5));
                const gy = Math.max(0, Math.min(n - 1, (y + 0.5) / K * n - 0.5));
                const x0 = Math.floor(gx), y0 = Math.floor(gy), x1 = Math.min(n - 1, x0 + 1), y1 = Math.min(n - 1, y0 + 1);
                const fx = gx - x0, fy = gy - y0;
                const v = norm[y0 * n + x0] * (1 - fx) * (1 - fy) + norm[y0 * n + x1] * fx * (1 - fy) +
                          norm[y1 * n + x0] * (1 - fx) * fy + norm[y1 * n + x1] * fx * fy;
                const [r, g, b] = jetRenk(v), o = (y * K + x) * 4;
                id.data[o] = r; id.data[o + 1] = g; id.data[o + 2] = b;
                id.data[o + 3] = Math.round(255 * (0.12 + 0.5 * v));  // düşük dikkat neredeyse saydam
            }
        }
        kctx.putImageData(id, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(kucuk, 0, 0, cv.width, cv.height);
    }

    // İki haritanın 49 bölge üzerindeki sıra (Spearman) korelasyonu
    function spearman(a, b) {
        const sira = x => { const s = x.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]); const r = new Array(x.length); s.forEach(([, i], k) => { r[i] = k; }); return r; };
        const ra = sira(a), rb = sira(b), n = a.length, ma = (n - 1) / 2;
        let sab = 0, saa = 0, sbb = 0;
        for (let i = 0; i < n; i++) { const da = ra[i] - ma, db = rb[i] - ma; sab += da * db; saa += da * da; sbb += db * db; }
        return sab / Math.sqrt(saa * sbb || 1);
    }

    function gradcamOrtalama(v, indeksler) {
        const gc = v.gradcam || {};
        const haritalar = indeksler.map(i => gc[String(i)]).filter(Boolean).map(h => { const t = h.reduce((a, b) => a + b, 0) || 1; return h.map(x => x / t); });
        return haritalar.length ? ortalamaHarita(haritalar, haritalar.map((_, i) => i)) : null;
    }

    function xaiGoster(secim) {
        const v = xaiState.veri;
        if (!v) return;
        xaiState.secili = secim;
        const yontem = (elements.selXaiYontem && elements.selXaiYontem.value) || "dikkat";
        let harita = null, baslik = "", uyum = null;
        if (yontem === "gradcam" && v.dikkat) {
            const gc = v.gradcam || {};
            const varOlan = Object.keys(gc).map(Number);
            if (typeof secim === "number") {
                harita = gc[String(secim)] || null;
                baslik = `Grad-CAM: "${v.kelimeler[secim]}"`;
                if (!harita) {  // Grad-CAM yalnız bulgu/anatomi kelimeleri için hesaplanır; diğerlerinde dikkate düş
                    harita = v.dikkat[secim];
                    baslik = `"${v.kelimeler[secim]}": Grad-CAM yok, çapraz dikkat gösteriliyor`;
                }
            } else if (!varOlan.length) {
                harita = ortalamaHarita(v.dikkat, v.kelimeler.map((_, i) => i));
                baslik = "Grad-CAM hesaplanan kelime yok; tüm raporun ortalama dikkati gösteriliyor";
            } else {
                harita = gradcamOrtalama(v, varOlan);
                baslik = `Grad-CAM: bulgu kelimeleri ortalaması (${varOlan.length} kelime)`;
            }
            if (typeof secim === "number" && gc[String(secim)] && v.dikkat[secim]) uyum = spearman(v.dikkat[secim], gc[String(secim)]);
        } else if (v.dikkat) {
            if (secim === "tumu") {
                harita = ortalamaHarita(v.dikkat, v.kelimeler.map((_, i) => i));
                baslik = "Tüm rapor (kelimelerin ortalama dikkati)";
            } else if (secim === "klinik") {
                const ind = v.kelimeler.map((k, i) => KLINIK_KELIMELER.test(k) ? i : -1).filter(i => i >= 0);
                harita = ortalamaHarita(v.dikkat, ind.length ? ind : v.kelimeler.map((_, i) => i));
                baslik = `Bulgu/anatomi kelimeleri (${ind.length} kelime)`;
            } else {
                harita = v.dikkat[secim];
                baslik = `"${v.kelimeler[secim]}" kelimesi`;
                const gc = v.gradcam && v.gradcam[String(secim)];
                if (gc) uyum = spearman(harita, gc);
            }
        }
        xaiCiz(harita);
        elements.xaiTokens.querySelectorAll(".xai-tok").forEach(el => el.classList.toggle("sel", String(el.dataset.i) === String(secim)));
        const g = v.guven || [];
        const ort = g.length ? g.reduce((a, b) => a + b, 0) / g.length : null;
        const dusuk = g.filter(x => x < 0.4).length;
        const kutu = (et, deger, alt) => `<div class="xai-stat"><span>${et}</span><b>${deger}</b>${alt ? `<small>${alt}</small>` : ""}</div>`;
        elements.xaiStats.innerHTML =
            kutu("Gösterilen", escapeHtml(baslik || "Dikkat haritası yok"), "") +
            kutu("Ortalama kelime güveni", ort === null ? "-" : `%${(ort * 100).toFixed(1)}`, `${g.length} kelime · ${dusuk} düşük güvenli`) +
            (harita ? kutu("En çok bakılan bölge", bolgeAdi(harita, v.izgara || 7), `En yoğun 5 bölgenin harita payı: %${(odakPayi(harita) * 100).toFixed(0)} (eşit dağılımda %${(500 / harita.length).toFixed(0)})`) : "") +
            (typeof secim === "number" && g[secim] !== undefined ? kutu("Bu kelimenin güveni", `%${(g[secim] * 100).toFixed(1)}`, "") : "") +
            (uyum !== null ? kutu("Dikkat ↔ Grad-CAM uyumu", `ρ = ${uyum.toFixed(2)}`, uyum >= 0.5 ? "iki yöntem aynı bölgeleri gösteriyor" : (uyum >= 0.2 ? "kısmen uyumlu" : "yöntemler farklı bölgeleri gösteriyor: dikkat haritasını temkinli yorumlayın")) : "");
    }

    function renderXai(modelData, data) {
        if (!elements.xaiCanvas) return;
        const v = modelData && modelData.xai;
        xaiState.veri = v || null;
        if (!v || !v.kelimeler || !v.kelimeler.length) {
            elements.xaiTokens.innerHTML = "";
            elements.xaiStats.innerHTML = "";
            elements.xaiAciklama.textContent = "Bu analiz için açıklanabilirlik verisi yok.";
            xaiCiz(null);
            return;
        }
        elements.xaiAciklama.textContent = v.dikkat
            ? `${modelData.name || "Seçili model"} raporu kelime kelime üretirken görüntünün 7×7 = 49 bölgesinden yararlanır. Varsayılan Grad-CAM haritası, bulgu kelimelerinin olasılığını artıran bölgeleri; çapraz dikkat haritası ise kod çözücünün her kelimede hangi bölgelerden bilgi aldığını gösterir. Haritalar ${v.girdi_goruntusu === "segmented_cleaned" ? "modele verilen YOLO maskeli görüntü" : "modele verilen ham röntgen"} üzerinde gösterir. Kelimeler modelin ürettiği İngilizce özgün metindir.`
            : `${modelData.name || "Seçili model"} LSTM kod çözücü kullanır: görüntü tek bir vektöre indirgendiği için bölgesel dikkat haritası üretilemez. Yalnızca kelime güvenleri gösterilir. Bu, LSTM modellerinin açıklanabilirlik açısından da zayıf olduğunu gösterir.`;
        elements.xaiTokens.innerHTML = v.kelimeler.map((k, i) => {
            const g = v.guven ? v.guven[i] : null;
            const cls = g === null ? "" : (g >= 0.7 ? "ok" : (g >= 0.4 ? "mid" : "low"));
            const klinik = KLINIK_KELIMELER.test(k) ? " klinik" : "";
            const gc = v.gradcam && v.gradcam[String(i)] ? " gc" : "";
            return `<button type="button" class="xai-tok ${cls}${klinik}${gc}" data-i="${i}" title="güven: ${g === null ? "-" : (g * 100).toFixed(1) + "%"}${gc ? " · Grad-CAM var" : ""}">${escapeHtml(k)}</button>`;
        }).join(" ");
        const kaynak = data && data.images ? (data.images[v.girdi_goruntusu] || data.images.original) : null;
        const gcVar = v.gradcam && Object.keys(v.gradcam).length;
        if (elements.selXaiYontem) {
            elements.selXaiYontem.disabled = !v.dikkat;
            if (!gcVar && elements.selXaiYontem.value === "gradcam") elements.selXaiYontem.value = "dikkat";
            else if (gcVar && !xaiState.yontemSecildi) elements.selXaiYontem.value = "gradcam";
        }
        const ilk = v.dikkat ? "tumu" : null;
        if (kaynak && kaynak !== xaiState.girdi) {
            xaiState.girdi = kaynak;
            xaiState.img = new Image();
            xaiState.img.onload = () => xaiGoster(xaiState.secili);
            xaiState.img.src = kaynak;
        }
        xaiGoster(ilk);
    }

    // ================= TEZ VE MODEL BİLGİSİ PENCERESİ =================
    function renderInfoModal(data) {
        const kutu = elements.infoModalBody;
        if (!kutu || !data || !data.modeller) return;
        const seg = data.modeller.find(m => m.tur === "bolutleme");
        const rapor = data.modeller.filter(m => m.tur === "rapor").sort((a, b) => a.sira - b.sira);

        // Aynı kodlayıcı + kod çözücü + eğitim yöntemi: ham ve YOLO'lu sürümler tek kartta
        const gruplar = [];
        rapor.forEach(m => {
            const anahtar = `${m.encoder}|${m.decoder}|${m.tarif || "v1"}`;
            let g = gruplar.find(x => x.anahtar === anahtar);
            if (!g) { g = { anahtar, ham: null, yolo: null, tarif: m.tarif || "v1" }; gruplar.push(g); }
            if (m.bolutleme) g.yolo = m; else g.ham = m;
        });
        const sonucSatiri = (m, etiket) => {
            if (!m) return "";
            const r = m.sonuc || {};
            const hucre = k => (r[k] === undefined || r[k] === null) ? "-" : fmtPct(r[k]);
            return `<tr${m.varsayilan ? ' class="info-onerilen"' : ""}><td>${etiket}${m.varsayilan ? " ★" : ""}</td><td>${hucre("bleu4")}</td><td>${hucre("rougeL")}</td><td>${hucre("meteor")}</td><td>${hucre("ce_f1")}</td><td>${hucre("benzersiz_rapor_orani")}</td></tr>`;
        };
        const maddeler = d => d ? `
            <dl class="info-dl">
                <dt><i data-lucide="cog"></i> Nasıl çalışır?</dt><dd>${escapeHtml(d.nasil)}</dd>
                <dt><i data-lucide="thumbs-up"></i> Güçlü yönü</dt><dd>${escapeHtml(d.guclu)}</dd>
                <dt><i data-lucide="thumbs-down"></i> Zayıf yönü</dt><dd>${escapeHtml(d.zayif)}</dd>
                <dt><i data-lucide="book-open"></i> Dayandığı çalışmalar</dt><dd class="info-ref">${escapeHtml(d.dayanak)}</dd>
            </dl>` : "";
        const kart = g => {
            const m = g.ham || g.yolo;
            const onerilen = (g.ham && g.ham.varsayilan) || (g.yolo && g.yolo.varsayilan);
            return `
            <div class="info-model-card ${onerilen ? "onerilen" : ""}">
                <div class="info-model-head">
                    <div>
                        <h5>${escapeHtml(m.encoder)} + ${escapeHtml(m.decoder)}</h5>
                        <span class="info-sub">${g.tarif.toUpperCase()} eğitim · ${escapeHtml(m.aciklama || "")}</span>
                    </div>
                    ${onerilen ? `<span class="info-badge"><i data-lucide="star"></i> Önerilen model</span>` : ""}
                </div>
                ${maddeler(m.detay)}
                ${g.ham && g.ham.xai ? `<p class="info-xai-note"><i data-lucide="scan-eye"></i> <span><b>Açıklanabilirlik ölçümü (${g.ham.xai.goruntu} test görüntüsü):</b> akciğer bulgusu kelimelerinde dikkatin akciğere yönelimi ${fmtNum(g.ham.xai.akciger_kaldirma, 2)} (1 = rastgele; işlev kelimelerinde ${fmtNum(g.ham.xai.islev_kaldirma, 2)})${g.ham.xai.gradcam_akciger_kaldirma ? `, Grad-CAM'de ${fmtNum(g.ham.xai.gradcam_akciger_kaldirma, 2)}` : ""}; "right"/"left" kelimelerinde doğru tarafa düşen dikkat %${fmtNum(g.ham.xai.right, 0)} / %${fmtNum(g.ham.xai.left, 0)}; ortalama güven ile ROUGE-L korelasyonu ρ = ${fmtNum(g.ham.xai.guven_rougeL_rho, 2)}.</span></p>` : ""}
                ${g.ham && g.ham.kod_cozme_notu ? `<p class="info-yolo-note"><i data-lucide="settings-2"></i> ${escapeHtml(g.ham.kod_cozme_notu)}</p>` : ""}
                ${g.yolo && g.yolo.detay && g.yolo.detay.yolo_notu ? `<p class="info-yolo-note"><i data-lucide="scissors"></i> ${escapeHtml(g.yolo.detay.yolo_notu)}</p>` : ""}
                <table class="info-table"><thead><tr><th>Sürüm</th><th>BLEU-4</th><th>ROUGE-L</th><th>METEOR</th><th>CE-F1</th><th>Benzersiz</th></tr></thead>
                <tbody>${sonucSatiri(g.ham, "Ham röntgen")}${sonucSatiri(g.yolo, "YOLO maskeli")}</tbody></table>
            </div>`;
        };
        const yoloKart = seg ? `
            <div class="info-model-card">
                <div class="info-model-head"><div><h5>${escapeHtml(seg.ad)}</h5><span class="info-sub">Akciğer bölütleme · ${seg.sonuc ? `Dice ${fmtPct(seg.sonuc.dice)} · IoU ${fmtPct(seg.sonuc.iou)}` : ""}</span></div></div>
                ${maddeler(seg.detay)}
            </div>` : "";

        kutu.innerHTML = `
            <section class="info-sec">
                <h4><i data-lucide="workflow"></i> Sistem nasıl çalışır?</h4>
                <ol class="info-akis">
                    <li><b>Görüntü:</b> PA göğüs röntgeni yüklenir (MIMIC-CXR, 23.533 görüntü: 18.826 eğitim / 2.353 doğrulama / 2.354 test).</li>
                    <li><b>Bölütleme (YOLO11n-seg):</b> sağ ve sol akciğer maskelenir. Önerilen akışta maske hekime gösterilir; isteğe bağlı olarak rapor modeline ön filtre olarak da verilebilir.</li>
                    <li><b>Kodlayıcı (CNN / Swin):</b> 224×224 görüntü, 7×7 = 49 bölgeden oluşan bir öznitelik ızgarasına dönüştürülür; her bölge 256 boyutlu bir vektöre izdüşürülür.</li>
                    <li><b>Kod çözücü (Transformer):</b> 3 katman ve 8 dikkat başlığıyla raporu kelime kelime yazar. Her kelimede öz-dikkat ile önceki kelimelere, çapraz dikkat ile 49 görüntü bölgesine bakar; ışın araması (beam search) ile en olası cümle seçilir.</li>
                    <li><b>Çeviri ve klinik karar desteği:</b> İngilizce rapor yerel MarianMT modeliyle Türkçeye çevrilir (veri dışarı gönderilmez). Kural tabanlı etiketleyici bulguları cümle düzeyinde olumsuzluğu dikkate alarak çıkarır, triyaj ve ICD-10 önerisi üretir.</li>
                    <li><b>Açıklanabilirlik:</b> YOLO maskesi, kelime bazında dikkat ısı haritası ve kelime güveni hekime sunulur; son karar hekimin onay/düzenleme ekranındadır.</li>
                </ol>
            </section>
            <section class="info-sec">
                <h4><i data-lucide="scan"></i> Bölütleme modeli</h4>
                ${yoloKart}
            </section>
            <section class="info-sec">
                <h4><i data-lucide="cpu"></i> Rapor üretim modelleri</h4>
                <p class="info-lead">Kodlayıcı görüntüyü “görür”, kod çözücü raporu “yazar”. V1 modelleri sabit öğrenme oranıyla, V2 modelleri aynı mimaride daha modern bir eğitim yöntemiyle (AdamW, ısınmalı kosinüs öğrenme oranı, etiket yumuşatma, erken durdurma) eğitilmiştir. V2 grubunda yalnızca kodlayıcı değiştirilerek adil bir karşılaştırma yapılmıştır. Değerler ${data.dataset_info ? data.dataset_info.test_count.toLocaleString("tr-TR") : ""} görüntülük test setindendir.</p>
                <div class="info-grid">${gruplar.filter(g => g.tarif === "v2").map(kart).join("")}</div>
                <h4 class="info-h-alt">V1 eğitim: ilk modeller</h4>
                <div class="info-grid">${gruplar.filter(g => g.tarif !== "v2").map(kart).join("")}</div>
            </section>
            <section class="info-sec">
                <h4><i data-lucide="scan-eye"></i> Açıklanabilirlik (XAI) katmanları</h4>
                <ul class="info-list">
                    <li><b>Bölütleme maskesi:</b> modelin akciğer olarak kabul ettiği alan görüntü üzerinde gösterilir.</li>
                    <li><b>Kelime bazında dikkat ısı haritası:</b> rapordaki her kelime için kod çözücünün çapraz dikkat ağırlıkları (3 katman × 8 başlık ortalaması) 7×7 bölge olarak görüntüye yansıtılır. “Açıklanabilirlik” sekmesinde bir kelimeye tıklayarak o kelimede bakılan bölge görülebilir.</li>
                    <li><b>Kelime güveni:</b> her kelimenin olasılığı renklendirilir (yeşil ≥ %70, sarı %40–70, kırmızı &lt; %40). Düşük güvenli kelimeler hekimin özellikle kontrol etmesi gereken yerlerdir.</li>
                    <li><b>Şeffaf klinik çıkarım:</b> triyaj kararları açık kurallara dayanır; hangi bulgunun hangi risk düzeyine yol açtığı ve olumsuzlanan bulgular etiket olarak gösterilir.</li>
                    <li><b>Grad-CAM (varsayılan):</b> bulgu ve anatomi kelimeleri için, kelimenin olasılığının görüntü özniteliklerine göre gradyanından hesaplanan ikinci bir harita. Kelimeye tıklandığında dikkat ile Grad-CAM arasındaki uyum (Spearman ρ) da gösterilir.</li><li><b>Doğrulama sonucu (300 test görüntüsü):</b> Grad-CAM akciğer bulgu kelimelerinde akciğer alanına rastgele dağılımdan %24 fazla yönelirken, önerilen modelin çapraz dikkati rastgele düzeyin altında kalmış ve kütlesinin %55’i görüntü kenarlarında toplanmıştır; iki yöntem arasındaki uyum rastgele düzeydedir. Kelime güveni ise anlamlıdır: güven arttıkça kelimenin doğru olma oranı %40’tan %64’e yükselmektedir.</li><li><b>Sınırlılık:</b> dikkat ağırlıkları nedensel bir açıklama değildir (Jain ve Wallace, 2019). Haritalar raporun doğruluğunun kanıtı değil, hekimin nereyi kontrol etmesi gerektiğini gösteren yardımcı araçlardır.</li>
                </ul>
            </section>
            <section class="info-sec">
                <h4><i data-lucide="ruler"></i> Metrikler ne ölçer?</h4>
                <ul class="info-list">
                    <li><b>BLEU-1..4:</b> üretilen rapordaki 1–4 kelimelik dizilerin gerçek raporda geçme oranı (kelime örtüşmesi).</li>
                    <li><b>ROUGE-L:</b> iki rapordaki en uzun ortak kelime dizisine dayanan F1.</li>
                    <li><b>METEOR:</b> eş anlamlı ve kök eşleşmelerini de sayan, kelime sırasını cezalandıran örtüşme ölçüsü.</li>
                    <li><b>CE-F1 (yaklaşık):</b> klinik doğruluk. İki rapordan 14 bulgu etiketi çıkarılır ve eşleşmeleri ölçülür. Kelime metrikleri yüksek olsa da bulgu yanlışsa bu metrik düşer.</li>
                    <li><b>Benzersiz rapor oranı:</b> modelin her hastaya ne kadar farklı rapor yazdığı. Düşük oran, ezberlenmiş kalıp rapor demektir.</li>
                </ul>
            </section>`;
        if (window.lucide) lucide.createIcons();
    }

    function renderActiveModel(modelId, data) {
        if (!data) return;

        // data.models içerisinde o model var mı kontrol et
        const modelData = (data.models && data.models[modelId]) ? data.models[modelId] : {
            vlm_report: data.vlm_report,
            cdss: data.cdss,
            metrics: data.ground_truth ? data.ground_truth.metrics : null,
            architecture: "YOLO + VLM Modeli"
        };

        const vlm = modelData.vlm_report;
        const cdss = modelData.cdss;
        const metrics = modelData.metrics;

        // 0. Bu model ön bölütleme kullanıyor mu? Kullanmıyorsa YOLO bilgileri yalnızca karşılaştırma içindir.
        applySegmentationState(modelData);

        // 1. CDSS Triyaj & Risk Rozeti
        const en = state.reportLang === "en";
        elements.triageBadge.textContent = (en && cdss.urgency_label_en) || cdss.urgency_label;
        elements.triageBadge.style.backgroundColor = cdss.urgency_color;
        elements.triageSummary.textContent = (en ? cdss.clinical_summary_en : cdss.clinical_summary_tr) || rt("summary_default");
        
        elements.cdssTriageCard.style.borderColor = `${cdss.urgency_color}55`;
        elements.triageIconWrap.style.backgroundColor = `${cdss.urgency_color}22`;
        elements.triageIconWrap.style.color = cdss.urgency_color;

        // Triyaj kartındaki model kaynağı etiketi
        const sourceLabel = elements.cdssTriageCard.querySelector(".triage-model-source");
        if (sourceLabel) {
            sourceLabel.textContent = modelData.architecture || modelData.name;
        }

        // Klinik Etiketler
        elements.clinicalTagsContainer.innerHTML = "";
        cdss.tags.forEach(t => {
            const span = document.createElement("span");
            span.className = `c-tag ${t.type}`;
            span.textContent = (en && t.name_en) || t.name;
            elements.clinicalTagsContainer.appendChild(span);
        });

        // 2. Rapor bölümleri: seçilen dilde (Türkçe çeviri yoksa İngilizce + uyarı)
        const rapor = raporMetni(vlm);
        const secs = rapor.sections;
        elements.reportSecExam.textContent = secs.examination || "-";
        elements.reportSecInd.textContent = secs.indication || "-";
        elements.reportSecFind.textContent = secs.findings || "-";
        elements.reportSecImp.textContent = secs.impression || "-";
        elements.rawTokenBox.textContent = vlm.raw_report || "-";
        if (elements.mtNotice) {
            elements.mtNotice.style.display = state.reportLang === "tr" ? "flex" : "none";
            elements.mtNoticeText.textContent = rapor.ceviriYok ? rt("mt_unavailable") : rt("mt_notice");
        }

        // CDSS Tavsiye
        const oneriler = (en && cdss.recommendations_en) || cdss.recommendations;
        if (oneriler && oneriler.length > 0) {
            elements.cdssAdviceText.innerHTML = oneriler.map(r => `• ${escapeHtml(r)}`).join("<br>");
        }

        // 3. Doktor düzenleme alanı: hekim metni elle değiştirmediyse seçilen dildeki raporla doldur
        if (!state.editorAutoText || elements.doctorEditorText.value === state.editorAutoText || state.editorModelId !== modelId) {
            elements.doctorEditorText.value = rapor.text;
            state.editorAutoText = rapor.text;
            state.editorModelId = modelId;
        }

        // ICD-10 Kodları
        elements.icd10Chips.innerHTML = "";
        if (cdss.suggested_icd10 && cdss.suggested_icd10.length > 0) {
            cdss.suggested_icd10.forEach(codeObj => {
                const cSpan = document.createElement("span");
                cSpan.className = "icd-chip";
                cSpan.textContent = `${codeObj.code} - ${(en && codeObj.desc_en) || codeObj.desc}`;
                elements.icd10Chips.appendChild(cSpan);
            });
        }

        // 4. Ground Truth ve Akademik Metrikler (BLEU-1, BLEU-4, ROUGE-1, ROUGE-L)
        if (data.ground_truth && data.ground_truth.has_ground_truth) {
            elements.badgeGtAvailable.style.display = "inline-block";
            // İki sütun da seçilen dilde; metrikler her zaman İngilizce orijinaller üzerinden hesaplanır
            const gtTr = state.reportLang === "tr" ? data.ground_truth.report_text_tr : null;
            elements.gtReportText.textContent = gtTr || data.ground_truth.report_text;
            elements.gtPredText.textContent = rapor.text;  // çeviri yoksa raporMetni() zaten İngilizceye düşer
            if (elements.gtLangNote) {
                elements.gtLangNote.style.display = state.reportLang === "tr" ? "flex" : "none";
                elements.gtLangNote.querySelector("span").textContent = gtTr ? rt("gt_note") : rt("gt_note_no_tr");
            }

            if (metrics) {
                elements.valBleu1.textContent = `%${metrics.bleu1}`;
                elements.valBleu4.textContent = `%${metrics.bleu4}`;
                elements.valRouge1.textContent = `%${metrics.rouge1}`;
                elements.valRougeL.textContent = `%${metrics.rougeL}`;
            } else {
                elements.valBleu1.textContent = "-";
                elements.valBleu4.textContent = "-";
                elements.valRouge1.textContent = "-";
                elements.valRougeL.textContent = "-";
            }
        } else {
            elements.badgeGtAvailable.style.display = "none";
            elements.gtReportText.textContent = rt("gt_none");
            elements.gtPredText.textContent = rapor.text;
            if (elements.gtLangNote) elements.gtLangNote.style.display = "none";
            elements.valBleu1.textContent = "-";
            elements.valBleu4.textContent = "-";
            elements.valRouge1.textContent = "-";
            elements.valRougeL.textContent = "-";
        }

        // 5. Açıklanabilirlik sekmesi (dikkat ısı haritası + kelime güveni)
        renderXai(modelData, data);

        // 6. Yazdırılabilir Raporu Güncelle
        updatePrintableReport(data, modelData);

        if (window.lucide) lucide.createIcons();
    }

    // Yazdırılabilir Rapor Verilerini Hazırla
    function updatePrintableReport(data, modelData = null) {
        const now = new Date();
        const dateStr = now.toLocaleDateString(state.reportLang === "en" ? "en-GB" : "tr-TR");
        const reportNo = `MV-${now.getFullYear()}-${Math.floor(1000 + Math.random() * 9000)}`;

        const activeModel = modelData || (data.models ? data.models[state.selectedModel] : null);
        const cdss = activeModel ? activeModel.cdss : data.cdss;

        elements.printReportNo.textContent = reportNo;
        elements.printDate.textContent = dateStr;
        elements.printCaseId.textContent = state.activeCaseId ? state.activeCaseId.substring(0, 20) : "VAKA-GENEL";
        elements.printPatientId.textContent = `PT-${Math.floor(100000 + Math.random() * 900000)}`;
        const en = state.reportLang === "en";
        elements.printTriageLevel.textContent = (en && cdss.urgency_label_en) || cdss.urgency_label;
        if (elements.printModelName) elements.printModelName.textContent = activeModel ? (activeModel.name || activeModel.architecture) : "-";
        elements.printImgOrig.src = data.images.original;
        elements.printImgSeg.src = data.images.mask_overlay;
        elements.printReportText.textContent = elements.doctorEditorText.value;
        elements.printSegConf.textContent = `%${data.segmentation_metrics.avg_confidence}`;
        elements.printAreaRatio.textContent = `%${data.segmentation_metrics.mask_area_ratio}`;
        
        const firstIcd = cdss.suggested_icd10 && cdss.suggested_icd10[0] ? cdss.suggested_icd10[0].code : "R91.8";
        elements.printIcd10.textContent = firstIcd;
        elements.printDoctorName.textContent = elements.inputDocName.value;
    }

    // ==========================================
    // 6. İNTERAKTİF BÖLÜNMÜŞ ÖNCESİ/SONRASI SLİDER'I
    // ==========================================
    function setupSplitSlider() {
        let isDragging = false;

        const updatePosition = (clientX) => {
            const rect = elements.splitSliderContainer.getBoundingClientRect();
            let x = clientX - rect.left;
            x = Math.max(0, Math.min(x, rect.width));
            const percentage = (x / rect.width) * 100;

            state.sliderPosition = percentage;
            elements.splitAfterWrapper.style.clipPath = `inset(0 ${100 - percentage}% 0 0)`;
            elements.sliderHandle.style.left = `${percentage}%`;
        };

        elements.sliderHandle.addEventListener("mousedown", (e) => {
            isDragging = true;
            e.preventDefault();
        });

        window.addEventListener("mouseup", () => {
            isDragging = false;
        });

        window.addEventListener("mousemove", (e) => {
            if (!isDragging) return;
            updatePosition(e.clientX);
        });

        // Dokunmatik Ekran Desteği
        elements.sliderHandle.addEventListener("touchstart", (e) => {
            isDragging = true;
        }, { passive: true });

        window.addEventListener("touchend", () => {
            isDragging = false;
        });

        window.addEventListener("touchmove", (e) => {
            if (!isDragging || !e.touches[0]) return;
            updatePosition(e.touches[0].clientX);
        }, { passive: true });

        // Tıklayarak doğrudan pozisyona gitme
        elements.splitSliderContainer.addEventListener("click", (e) => {
            if (e.target === elements.sliderHandle || elements.sliderHandle.contains(e.target)) return;
            updatePosition(e.clientX);
        });
    }

    // Görünüm Modunu Değiştir (Split / Overlay / Cleaned / Raw)
    function setViewerMode(mode) {
        state.currentMode = mode;

        elements.modeButtons.forEach(btn => {
            btn.classList.toggle("active", btn.dataset.mode === mode);
        });

        if (!state.analysisData) return;

        const imgs = state.analysisData.images;

        if (mode === "split") {
            elements.splitSliderContainer.style.display = "block";
            elements.singleImgContainer.style.display = "none";
            elements.splitImgBefore.src = imgs.original;
            elements.splitImgAfter.src = imgs.mask_overlay;
            elements.splitAfterWrapper.style.clipPath = `inset(0 ${100 - state.sliderPosition}% 0 0)`;
            elements.sliderHandle.style.left = `${state.sliderPosition}%`;
        } else {
            elements.splitSliderContainer.style.display = "none";
            elements.singleImgContainer.style.display = "flex";

            if (mode === "overlay") {
                elements.singleStageImg.src = imgs.mask_overlay;
                elements.singleStageImg.style.opacity = state.maskOpacity;
            } else if (mode === "cleaned") {
                elements.singleStageImg.src = imgs.segmented_cleaned;
                elements.singleStageImg.style.opacity = 1;
            } else if (mode === "raw") {
                elements.singleStageImg.src = imgs.original;
                elements.singleStageImg.style.opacity = 1;
            }
        }
    }

    // ==========================================
    // 7. EĞİTİM & TEST VERİ SETİ KAYITLARI MODALI
    // ==========================================
    async function loadDatasetSummary() {
        try {
            const res = await fetch("/api/dataset-records/summary");
            const data = await res.json();
            if (data.splits) {
                if (elements.badgeTrainCount && data.splits.train) {
                    elements.badgeTrainCount.textContent = Number(data.splits.train.count).toLocaleString("tr-TR");
                }
                if (elements.badgeValCount && data.splits.val) {
                    elements.badgeValCount.textContent = Number(data.splits.val.count).toLocaleString("tr-TR");
                }
                if (elements.badgeTestCount && data.splits.test) {
                    elements.badgeTestCount.textContent = Number(data.splits.test.count).toLocaleString("tr-TR");
                }
            }
        } catch (err) {
            console.error("Veri seti özeti alınamadı:", err);
        }
    }

    async function openDatasetModal() {
        elements.datasetModal.style.display = "flex";
        await loadDatasetSplit(state.activeDatasetSplit);
    }

    async function loadDatasetSplit(split, searchQuery = "") {
        state.activeDatasetSplit = split;

        // Sekme vurgusu
        elements.dsTabButtons.forEach(btn => {
            btn.classList.toggle("active", btn.dataset.split === split);
        });

        // Etiket ve indirme linki
        const splitNames = {
            train: "Eğitim Seti (train_images.txt - 18.826 Görüntü)",
            val: "Doğrulama Seti (val_images.txt - 2.353 Görüntü)",
            test: "Test Seti (test_images.txt - 2.354 Görüntü)"
        };
        elements.currentSplitLabel.textContent = splitNames[split] || split;
        elements.btnDownloadDatasetTxt.href = `/api/dataset-records/download/${split}`;

        // Yükleme durumu
        elements.datasetLoadingState.style.display = "flex";
        elements.datasetFilesWrapper.style.display = "none";

        try {
            // Önbellekte varsa ve arama yoksa oradan kullan
            if (!searchQuery && state.datasetCache[split]) {
                renderDatasetTable(state.datasetCache[split], split);
                return;
            }

            const url = `/api/dataset-records/${split}?limit=1200${searchQuery ? `&search=${encodeURIComponent(searchQuery)}` : ""}`;
            const res = await fetch(url);
            const result = await res.json();

            if (!searchQuery) {
                state.datasetCache[split] = result;
            }

            renderDatasetTable(result, split);

        } catch (err) {
            console.error("Veri seti spliti yüklenemedi:", err);
            elements.datasetLoadingState.innerHTML = `<span style="color:#ef4444">Hata: Dosyalar yüklenemedi. (${err.message})</span>`;
        }
    }

    function renderDatasetTable(data, split) {
        elements.datasetLoadingState.style.display = "none";
        elements.datasetFilesWrapper.style.display = "block";

        const items = data.items || [];
        elements.datasetTableBody.innerHTML = "";

        if (items.length === 0) {
            elements.datasetTableBody.innerHTML = `<tr><td colspan="3" style="text-align:center; padding:2rem; color:var(--text-muted)">Arama kriterine uygun resim kaydı bulunamadı.</td></tr>`;
            elements.datasetFooterStatus.textContent = `0 adet resim eşleşti (Toplam: ${data.total})`;
            return;
        }

        const fragment = document.createDocumentFragment();
        items.forEach((fileName, index) => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td class="row-num">${index + 1}</td>
                <td class="file-name">${fileName}</td>
                <td><span class="file-badge ${split}">.${fileName.split('.').pop().toUpperCase()} / ${split.toUpperCase()}</span></td>
            `;
            fragment.appendChild(tr);
        });

        elements.datasetTableBody.appendChild(fragment);
        elements.datasetFooterStatus.textContent = `Toplam ${Number(data.total).toLocaleString('tr-TR')} adet ${split.toUpperCase()} resmi kayıtlıdır (${items.length} tanesi listeleniyor).`;
    }

    // ==========================================
    // 7.5. AŞAMA AŞAMA DENEY GÜNLÜĞÜ (1, 2, 3, 4...)
    // ==========================================
    async function loadExperimentsLog() {
        if (!elements.experimentsTimeline) return;
        try {
            const res = await fetch("/api/experiments");
            const data = await res.json();
            const experiments = data.experiments || [];
            if (elements.expTotalCount) {
                elements.expTotalCount.textContent = experiments.length;
            }
            renderExperiments(experiments);
        } catch (err) {
            console.error("Deney günlüğü yüklenemedi:", err);
            elements.experimentsTimeline.innerHTML = `<div style="color:#ef4444; padding:1rem;">Deney günlüğü yüklenemedi: ${err.message}</div>`;
        }
    }

    function renderExperiments(experiments) {
        if (!elements.experimentsTimeline) return;
        elements.experimentsTimeline.innerHTML = "";

        experiments.forEach(exp => {
            const isSota = exp.id === "exp-4" || (exp.status && exp.status.includes("SOTA")) || (exp.status && exp.status.includes("Önerilen"));
            const card = document.createElement("div");
            card.className = `exp-card ${isSota ? "is-sota" : ""}`;
            card.id = `card-${exp.id}`;

            const badgeBg = exp.badge_color ? `${exp.badge_color}22` : "rgba(6, 182, 212, 0.15)";
            const badgeBorder = exp.badge_color ? `${exp.badge_color}55` : "rgba(6, 182, 212, 0.4)";
            const badgeText = exp.badge_color || "var(--cyan-400)";

            // Metric cells
            const m = exp.metrics || {};
            let metricsHtml = "";
            
            if (m.dice && m.dice !== "-") {
                metricsHtml += `<div class="exp-metric-cell ${isSota ? "highlight" : ""}"><span class="exp-m-label">YOLO Dice</span><span class="exp-m-val">${m.dice}</span></div>`;
            }
            if (m.map50 && m.map50 !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">mAP50</span><span class="exp-m-val">${m.map50}</span></div>`;
            }
            if (m.bleu4 && m.bleu4 !== "-") {
                metricsHtml += `<div class="exp-metric-cell ${isSota ? "highlight" : ""}"><span class="exp-m-label">BLEU-4</span><span class="exp-m-val" style="color:${isSota ? '#10b981' : '#38bdf8'}">${m.bleu4}</span></div>`;
            }
            if (m.bleu1 && m.bleu1 !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">BLEU-1</span><span class="exp-m-val">${m.bleu1}</span></div>`;
            }
            if (m.rougeL && m.rougeL !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">ROUGE-L</span><span class="exp-m-val">${m.rougeL}</span></div>`;
            }
            if (m.top1_acc && m.top1_acc !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">Top-1 Acc</span><span class="exp-m-val">${m.top1_acc}</span></div>`;
            }
            if (m.top5_acc && m.top5_acc !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">Top-5 Acc</span><span class="exp-m-val">${m.top5_acc}</span></div>`;
            }
            if (m.val_loss && m.val_loss !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">Val Loss</span><span class="exp-m-val">${m.val_loss}</span></div>`;
            }
            if (m.perplexity && m.perplexity !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">Perplexity (PPL)</span><span class="exp-m-val">${m.perplexity}</span></div>`;
            }
            if (m.latency && m.latency !== "-") {
                metricsHtml += `<div class="exp-metric-cell"><span class="exp-m-label">Hız / Gecikme</span><span class="exp-m-val">${m.latency}</span></div>`;
            }

            // Components
            const c = exp.components || {};
            const compHtml = `
                <div class="exp-components-row">
                    <span class="exp-comp-chip"><i data-lucide="scan" style="width:12px;height:12px;"></i> Bölütleme: <strong>${c.segmentation || '-'}</strong></span>
                    <span class="exp-comp-chip"><i data-lucide="image" style="width:12px;height:12px;"></i> Omurga: <strong>${c.encoder || '-'}</strong></span>
                    <span class="exp-comp-chip"><i data-lucide="message-square" style="width:12px;height:12px;"></i> Dil Modeli: <strong>${c.decoder || '-'}</strong></span>
                    <span class="exp-comp-chip" style="margin-left:auto;"><i data-lucide="calendar" style="width:12px;height:12px;"></i> <strong>${exp.date || ''}</strong></span>
                </div>
            `;

            card.innerHTML = `
                <div class="exp-card-dot"></div>
                <div class="exp-header">
                    <div class="exp-header-left">
                        <span class="exp-trial-badge" style="background:${badgeBg}; border:1px solid ${badgeBorder}; color:${badgeText};">
                            <i data-lucide="award" style="width:12px;height:12px;"></i> DENEME ${exp.trial_num}
                        </span>
                        <h4 class="exp-title">${exp.title}</h4>
                        <span class="exp-phase-sub">${exp.phase} &bull; <em>${exp.architecture}</em></span>
                    </div>
                    <div class="exp-header-right">
                        <span class="exp-status-pill" style="background:${badgeBg}; color:${badgeText}; border:1px solid ${badgeBorder};">
                            <i data-lucide="${isSota ? 'check-circle-2' : 'info'}" style="width:12px;height:12px;"></i> ${exp.status}
                        </span>
                    </div>
                </div>

                ${compHtml}

                <div class="exp-metrics-grid">
                    ${metricsHtml}
                </div>

                <div class="exp-details-split">
                    <div class="exp-box exp-box-improved">
                        <div class="exp-box-title">
                            <i data-lucide="trending-up" style="width:14px;height:14px;"></i>
                            <span>Bu Deneme Neyi İyileştirdi? (Kazanım / Başarı)</span>
                        </div>
                        <p style="margin:0;">${exp.what_improved}</p>
                    </div>

                    <div class="exp-box exp-box-lesson ${isSota ? 'sota-final' : ''}">
                        <div class="exp-box-title">
                            <i data-lucide="${isSota ? 'trophy' : 'arrow-right-circle'}" style="width:14px;height:14px;"></i>
                            <span>${isSota ? 'Nihai Karar & Savunma Sonucu:' : 'Çıkarılan Ders & Neden Bir Sonraki Modele Geçildi?'}</span>
                        </div>
                        <p style="margin:0;">${exp.lesson_learned_next_step}</p>
                    </div>
                </div>
            `;

            elements.experimentsTimeline.appendChild(card);
        });

        // Add Experiment Placeholder Card at the end
        const placeholder = document.createElement("div");
        placeholder.className = "exp-add-placeholder";
        placeholder.innerHTML = `
            <i data-lucide="plus-circle"></i>
            <span>+ Yeni Eğitilen Modeli / Denemeyi Kaydet</span>
            <p>Swin Transformer, Med-Llama, ViT veya yeni denediğiniz mimarilerin test sonuçlarını günlüğe ekleyin</p>
        `;
        placeholder.addEventListener("click", openAddExpModal);
        elements.experimentsTimeline.appendChild(placeholder);

        if (window.lucide) lucide.createIcons();
    }

    function openAddExpModal() {
        if (elements.addExperimentModal) {
            elements.addExperimentModal.style.display = "flex";
            const form = document.getElementById("addExperimentForm");
            if (form) form.reset();
        }
    }

    function closeAddExpModal() {
        if (elements.addExperimentModal) {
            elements.addExperimentModal.style.display = "none";
        }
    }

    // ==========================================
    // 8. ETKİNLİK DİNLEYİCİLERİ (EVENT LISTENERS)
    // ==========================================
    function setupEventListeners() {
        // --- MODEL SEÇİM DROPDOWN DİNLENMESİ ---
        elements.modelSelectDropdown.addEventListener("change", (e) => {
            selectModel(e.target.value);
        });

        // --- VERİ SETİ KAYITLARI BUTONU VE MODALI ---
        elements.btnDatasetRecords.addEventListener("click", () => {
            openDatasetModal();
        });

        elements.btnCloseDatasetModal.addEventListener("click", () => {
            elements.datasetModal.style.display = "none";
        });

        elements.datasetModal.addEventListener("click", (e) => {
            if (e.target === elements.datasetModal) {
                elements.datasetModal.style.display = "none";
            }
        });

        // Split sekmeleri (Train / Val / Test)
        elements.dsTabButtons.forEach(btn => {
            btn.addEventListener("click", () => {
                const targetSplit = btn.dataset.split;
                elements.datasetFilterInput.value = "";
                loadDatasetSplit(targetSplit);
            });
        });

        // Veri seti içi filtreleme (debounce)
        let filterTimeout = null;
        elements.datasetFilterInput.addEventListener("input", (e) => {
            clearTimeout(filterTimeout);
            const q = e.target.value.trim();
            filterTimeout = setTimeout(() => {
                loadDatasetSplit(state.activeDatasetSplit, q);
            }, 300);
        });

        // Sol Panel Sekmeleri
        const tabs = [
            { btn: elements.tabFeatured, view: elements.featuredView },
            { btn: elements.tabUpload, view: elements.uploadView },
            { btn: elements.tabDataset, view: elements.datasetView }
        ];

        tabs.forEach(t => {
            t.btn.addEventListener("click", () => {
                tabs.forEach(o => {
                    o.btn.classList.remove("active");
                    o.view.classList.remove("active");
                });
                t.btn.classList.add("active");
                t.view.classList.add("active");
            });
        });

        // Dosya Yükleme Dropzone
        elements.btnBrowseFile.addEventListener("click", () => elements.fileInput.click());
        elements.dropzone.addEventListener("click", (e) => {
            if (e.target !== elements.btnBrowseFile) elements.fileInput.click();
        });

        elements.fileInput.addEventListener("change", (e) => {
            if (e.target.files && e.target.files[0]) {
                analyzeUploadedFile(e.target.files[0]);
            }
        });

        elements.dropzone.addEventListener("dragover", (e) => {
            e.preventDefault();
            elements.dropzone.classList.add("dragover");
        });

        elements.dropzone.addEventListener("dragleave", () => {
            elements.dropzone.classList.remove("dragover");
        });

        elements.dropzone.addEventListener("drop", (e) => {
            e.preventDefault();
            elements.dropzone.classList.remove("dragover");
            if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                analyzeUploadedFile(e.dataTransfer.files[0]);
            }
        });

        // Test Veri Seti Arama Çubuğu
        elements.datasetSearchInput.addEventListener("input", (e) => {
            const query = e.target.value.toLowerCase().trim();
            const items = elements.datasetList.querySelectorAll(".dataset-item");
            items.forEach(item => {
                const id = item.dataset.id.toLowerCase();
                item.style.display = id.includes(query) ? "flex" : "none";
            });
        });

        // Rastgele Vaka Butonu
        elements.btnRandomSample.addEventListener("click", () => {
            const items = Array.from(elements.datasetList.querySelectorAll(".dataset-item"));
            if (items.length > 0) {
                const randomItem = items[Math.floor(Math.random() * items.length)];
                randomItem.click();
            }
        });

        // Görünüm Modu Butonları (Split / Overlay / Cleaned / Raw)
        elements.modeButtons.forEach(btn => {
            btn.addEventListener("click", () => setViewerMode(btn.dataset.mode));
        });

        // Opaklık Slider
        elements.maskOpacitySlider.addEventListener("input", (e) => {
            const val = e.target.value;
            elements.maskOpacityVal.textContent = `%${val}`;
            state.maskOpacity = val / 100;
            elements.splitImgAfter.style.opacity = state.maskOpacity;
            if (state.currentMode === "overlay") {
                elements.singleStageImg.style.opacity = state.maskOpacity;
            }
        });

        // Tam Ekran
        elements.btnFullscreen.addEventListener("click", () => {
            if (!document.fullscreenElement) {
                elements.imageStage.requestFullscreen().catch(() => {});
            } else {
                document.exitFullscreen().catch(() => {});
            }
        });

        // Sıfırla
        elements.btnResetZoom.addEventListener("click", () => {
            state.sliderPosition = 50;
            elements.splitAfterWrapper.style.clipPath = "inset(0 50% 0 0)";
            elements.sliderHandle.style.left = "50%";
        });

        // Rapor Sekmeleri (VLM Raporu / Ground Truth / Doktor Onay)
        elements.rtabButtons.forEach(btn => {
            btn.addEventListener("click", () => {
                elements.rtabButtons.forEach(b => b.classList.remove("active"));
                elements.reportPanes.forEach(p => p.classList.remove("active"));

                btn.classList.add("active");
                const targetPane = document.getElementById(btn.dataset.tab);
                if (targetPane) targetPane.classList.add("active");
            });
        });

        // Raporu Kopyala
        elements.btnCopyReport.addEventListener("click", () => {
            if (!state.analysisData) return;
            const activeModel = state.analysisData.models ? state.analysisData.models[state.selectedModel] : null;
            const textToCopy = activeModel ? raporMetni(activeModel.vlm_report).text : elements.doctorEditorText.value;
            navigator.clipboard.writeText(textToCopy);
            alert(rt("copied"));
        });

        // Editöre Aktar
        elements.btnTransferToEditor.addEventListener("click", () => {
            const doctorTabBtn = document.querySelector('[data-tab="doctorEditTab"]');
            if (doctorTabBtn) doctorTabBtn.click();
        });

        // Hızlı Klinik Şablonlar
        document.querySelectorAll(".template-chip").forEach(chip => {
            chip.addEventListener("click", () => {
                const phrase = chip.dataset[state.reportLang === "en" ? "phraseEn" : "phraseTr"] || chip.dataset.phrase;
                elements.doctorEditorText.value += `\n- ${phrase}`;
            });
        });

        // Raporu Yazdır / PDF İndir
        elements.btnPrintReport.addEventListener("click", () => {
            if (state.analysisData) {
                updatePrintableReport(state.analysisData);
            }
            window.print();
        });

        // Tema Değiştirme
        elements.btnThemeToggle.addEventListener("click", () => {
            state.theme = state.theme === "dark" ? "light" : "dark";
            document.documentElement.setAttribute("data-theme", state.theme);
            elements.themeIcon.setAttribute("data-lucide", state.theme === "dark" ? "sun" : "moon");
            if (window.lucide) lucide.createIcons();
        });

        // Tez Bilgi Modalı
        elements.btnQuickGuide.addEventListener("click", () => {
            elements.infoModal.style.display = "flex";
        });

        elements.btnCloseModal.addEventListener("click", () => {
            elements.infoModal.style.display = "none";
        });

        if (elements.xaiTokens) {
            elements.xaiTokens.addEventListener("click", (e) => {
                const t = e.target.closest(".xai-tok");
                if (t) xaiGoster(Number(t.dataset.i));
            });
        }
        if (elements.btnXaiTumu) elements.btnXaiTumu.addEventListener("click", () => xaiGoster("tumu"));
        const btnXaiKlinik = document.getElementById("btnXaiKlinik");
        if (btnXaiKlinik) btnXaiKlinik.addEventListener("click", () => xaiGoster("klinik"));
        if (elements.chkXaiOverlay) elements.chkXaiOverlay.addEventListener("change", () => xaiGoster(xaiState.secili));
        if (elements.selXaiYontem) elements.selXaiYontem.addEventListener("change", () => { xaiState.yontemSecildi = true; xaiGoster(xaiState.secili); });

        elements.infoModal.addEventListener("click", (e) => {
            if (e.target === elements.infoModal) elements.infoModal.style.display = "none";
        });

        // --- MODEL KIYASLAMA & METRİK ANALİZ MODALI ---
        if (elements.btnOpenBenchmarkModal) {
            elements.btnOpenBenchmarkModal.addEventListener("click", () => {
                elements.benchmarkModal.style.display = "flex";
                loadModelRegistry();
                loadExperimentsLog();
            });
        }

        if (elements.btnStripBenchmark) {
            elements.btnStripBenchmark.addEventListener("click", () => {
                elements.benchmarkModal.style.display = "flex";
                loadModelRegistry();
                loadExperimentsLog();
            });
        }

        if (elements.btnCloseBenchmarkModal) {
            elements.btnCloseBenchmarkModal.addEventListener("click", () => {
                elements.benchmarkModal.style.display = "none";
            });
        }

        if (elements.benchmarkModal) {
            elements.benchmarkModal.addEventListener("click", (e) => {
                if (e.target === elements.benchmarkModal) {
                    elements.benchmarkModal.style.display = "none";
                }
            });
        }

        // --- YENİ DENEME / MODEL EKLEME MODALI DİNLENMESİ ---
        if (elements.btnOpenAddExpModal) {
            elements.btnOpenAddExpModal.addEventListener("click", openAddExpModal);
        }

        if (elements.btnCloseAddExpModal) {
            elements.btnCloseAddExpModal.addEventListener("click", closeAddExpModal);
        }

        if (elements.btnCancelAddExp) {
            elements.btnCancelAddExp.addEventListener("click", closeAddExpModal);
        }

        if (elements.addExperimentModal) {
            elements.addExperimentModal.addEventListener("click", (e) => {
                if (e.target === elements.addExperimentModal) {
                    closeAddExpModal();
                }
            });
        }

        if (elements.addExperimentForm) {
            elements.addExperimentForm.addEventListener("submit", async (e) => {
                e.preventDefault();
                const payload = {
                    title: document.getElementById("inpExpTitle").value.trim(),
                    phase: document.getElementById("inpExpPhase").value.trim(),
                    architecture: document.getElementById("inpExpArch").value.trim() || "Özel Hibrit Mimari",
                    components: {
                        segmentation: document.getElementById("inpExpSeg").value.trim() || "YOLOv11-seg",
                        encoder: document.getElementById("inpExpEnc").value.trim() || "DenseNet-121",
                        decoder: document.getElementById("inpExpDec").value.trim() || "Transformer"
                    },
                    metrics: {
                        dice: document.getElementById("inpExpDice").value.trim() || "%96.7",
                        bleu4: document.getElementById("inpExpBleu4").value.trim() || "%14.0",
                        rougeL: document.getElementById("inpExpRougeL").value.trim() || "%40.0",
                        top1_acc: document.getElementById("inpExpTop1").value.trim() || "%80.0",
                        val_loss: document.getElementById("inpExpValLoss").value.trim() || "1.80",
                        perplexity: document.getElementById("inpExpPpl").value.trim() || "6.2",
                        latency: document.getElementById("inpExpLatency").value.trim() || "50 ms"
                    },
                    status: "Tamamlandı (Yeni Deneme)",
                    badge_color: "#06b6d4",
                    what_improved: document.getElementById("inpExpWhatImproved").value.trim(),
                    lesson_learned_next_step: document.getElementById("inpExpLesson").value.trim()
                };

                try {
                    const btn = document.getElementById("btnSaveExperiment");
                    if (btn) btn.disabled = true;
                    const res = await fetch("/api/experiments", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    });
                    const result = await res.json();
                    if (result.success) {
                        closeAddExpModal();
                        await loadExperimentsLog();
                        alert(`Harika! "${payload.title}" başarıyla deneme günlüğüne eklendi.`);
                    }
                } catch (err) {
                    alert("Kayıt sırasında hata oluştu: " + err.message);
                } finally {
                    const btn = document.getElementById("btnSaveExperiment");
                    if (btn) btn.disabled = false;
                }
            });
        }

        // Benchmark Sekme Geçişleri
        elements.bTabButtons.forEach(btn => {
            btn.addEventListener("click", () => {
                elements.bTabButtons.forEach(b => b.classList.remove("active"));
                elements.bTabPanes.forEach(p => p.classList.remove("active"));
                btn.classList.add("active");
                const targetPane = document.getElementById(btn.dataset.tab);
                if (targetPane) targetPane.classList.add("active");
                if (window.lucide) lucide.createIcons();
            });
        });

        // Rapor dili (Türkçe / English)
        if (elements.reportLangToggle) {
            elements.reportLangToggle.addEventListener("click", (e) => {
                const btn = e.target.closest(".rl-btn");
                if (!btn || btn.dataset.lang === state.reportLang) return;
                state.reportLang = btn.dataset.lang;
                try { localStorage.setItem("medivision_report_lang", state.reportLang); } catch (err) {}
                applyReportLanguage();
                if (state.analysisData) renderActiveModel(state.selectedModel, state.analysisData);
            });
        }

        // Kıyaslama tablosundan doğrudan model seçme (butonlar dinamik üretildiği için delegasyon)
        if (elements.benchmarkModal) {
            elements.benchmarkModal.addEventListener("click", (e) => {
                const btn = e.target.closest(".btn-switch-model");
                if (!btn) return;
                const modelId = btn.dataset.model;
                if (modelId && MODEL_CONFIGS[modelId] && MODEL_CONFIGS[modelId].yuklu) {
                    selectModel(modelId);
                    elements.benchmarkModal.style.display = "none";
                }
            });
        }

        // Tooltip Açıklamaları (❓ Soru İşareti İkonları - Tıklama ve Dokunma Desteği)
        document.querySelectorAll(".tooltip-icon").forEach(icon => {
            icon.addEventListener("click", (e) => {
                e.stopPropagation();
                const content = icon.nextElementSibling;
                if (!content) return;
                const wasActive = content.classList.contains("is-active");
                document.querySelectorAll(".css-tooltip-content").forEach(c => c.classList.remove("is-active"));
                if (!wasActive) {
                    content.classList.add("is-active");
                }
            });
        });

        // Sayfa tıklamasında açık olan tooltip'leri kapat
        document.addEventListener("click", () => {
            document.querySelectorAll(".css-tooltip-content").forEach(c => c.classList.remove("is-active"));
        });
    }

    // Tüm fonksiyon ve sabitler tanımlandıktan sonra uygulamayı başlat
    initSystem();
});
