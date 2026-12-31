#include "platform/platform.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace eng::platform {

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data(other.data), size(other.size), fd(other.fd) {
    other.data = nullptr;
    other.size = 0;
    other.fd = -1;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data = other.data;
        size = other.size;
        fd = other.fd;
        other.data = nullptr;
        other.size = 0;
        other.fd = -1;
    }
    return *this;
}

void MappedFile::close() {
    if (data != nullptr && size > 0) {
        ::munmap(const_cast<uint8_t*>(data), size);
    }
    if (fd >= 0) {
        ::close(fd);
    }
    data = nullptr;
    size = 0;
    fd = -1;
}

bool map_file_readonly(const char* path, MappedFile& out, std::string& err) {
    out.close();

    if (path == nullptr || path[0] == '\0') {
        err = "empty file path";
        return false;
    }

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        err = std::string("open failed: ") + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }

    if (!S_ISREG(st.st_mode)) {
        err = "path is not a regular file";
        ::close(fd);
        return false;
    }

    if (st.st_size <= 0) {
        err = "file is empty";
        ::close(fd);
        return false;
    }

    size_t file_size = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        err = std::string("mmap failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }

    out.data = static_cast<const uint8_t*>(ptr);
    out.size = file_size;
    out.fd = fd;
    return true;
}

uint64_t now_ns() {
    struct timespec ts{};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

uint32_t cpu_count() {
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) {
        return 1;
    }
    return static_cast<uint32_t>(n);
}

uint32_t physical_cores() {
    uint32_t cores = 0;
#if defined(__APPLE__)
    int32_t n = 0;
    size_t size = sizeof(n);
    if (::sysctlbyname("hw.physicalcpu", &n, &size, nullptr, 0) == 0 && n > 0) {
        cores = static_cast<uint32_t>(n);
    }
#elif defined(__linux__)
    // A core is counted at the first of its threads.
    cpu_set_t usable;
    CPU_ZERO(&usable);
    if (::sched_getaffinity(0, sizeof(usable), &usable) != 0) {
        return cpu_count();
    }
    cpu_set_t counted;
    CPU_ZERO(&counted);
    for (uint32_t i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &usable)) {
            continue;
        }
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", i);
        unsigned first = i;
        if (std::FILE* f = std::fopen(path, "r"); f != nullptr) {
            if (std::fscanf(f, "%u", &first) != 1 || first >= CPU_SETSIZE) {
                first = i;
            }
            std::fclose(f);
        }
        if (!CPU_ISSET(first, &counted)) {
            CPU_SET(first, &counted);
            ++cores;
        }
    }
#endif
    return cores != 0 ? cores : cpu_count();
}

} // namespace eng::platform
